"""幻想郷 真斉幻想禄：AI自律内面メモリ（3層記憶管理・幕締め差分＆裏時間進行・新規キャラ原作準拠登録・公開事実メモ一括抽出・ブラインドUI）"""
import json
import re
import uuid
from google.genai import types
import streamlit as st
from story_prompts import (
    CUSTOM_SAFETY_SETTINGS,
    is_refusal_response,
    sanitize_for_api,
)

AI_MEMORY_MAX_ANCHORS = 10
AI_MEMORY_MAX_HISTORY = 5
SHARED_FACTS_MAX_ITEMS = 12

STOP_SHORT_WORDS = {
    "真斉",
    "お前",
    "私",
    "僕",
    "俺",
    "貴方",
    "あなた",
    "妹様",
    "お姉様",
    "人間",
    "妖怪",
    "魔法",
    "神社",
    "天狗",
    "河童",
    "幻想",
    "世界",
    "大結界",
}


def make_empty_ai_memory():
  return {
      "impression": "",
      "agenda": "",
      "anchors": [],
      "updated_act": 0,
      "updated_story_date": "",
  }


def normalize_shared_facts(raw_facts):
  """公開用の客観事実・約束メモ（ネタバレなし）を list[str] に正規化する"""
  if not raw_facts:
    return []
  if isinstance(raw_facts, str):
    items = [line.strip() for line in raw_facts.splitlines() if line.strip()]
  elif isinstance(raw_facts, list):
    items = [str(x).strip() for x in raw_facts if str(x).strip()]
  else:
    return []

  cleaned = []
  seen = set()
  for it in items:
    s = re.sub(r"^[・•\-\*●○◆◇\s]+", "", it).strip()
    if not s or s in seen:
      continue
    seen.add(s)
    cleaned.append(s)
    if len(cleaned) >= SHARED_FACTS_MAX_ITEMS:
      break
  return cleaned


def normalize_ai_memory(mem):
  if not isinstance(mem, dict):
    return make_empty_ai_memory()
  raw_anchors = mem.get("anchors", [])
  if isinstance(raw_anchors, str):
    raw_anchors = [
        s.strip() for s in re.split(r"[\n/／]+", raw_anchors) if s.strip()
    ]
  elif not isinstance(raw_anchors, list):
    raw_anchors = []
  clean_anchors = [str(a).strip() for a in raw_anchors if str(a).strip()][
      :AI_MEMORY_MAX_ANCHORS
  ]
  try:
    updated_act = int(mem.get("updated_act", 0) or 0)
  except (TypeError, ValueError):
    updated_act = 0
  return {
      "impression": str(mem.get("impression", "") or "").strip(),
      "agenda": str(mem.get("agenda", "") or "").strip(),
      "anchors": clean_anchors,
      "updated_act": updated_act,
      "updated_story_date": str(
          mem.get("updated_story_date", "") or ""
      ).strip(),
  }


def has_ai_memory_content(mem):
  norm = normalize_ai_memory(mem)
  return bool(norm["impression"] or norm["agenda"] or norm["anchors"])


def normalize_ai_memory_history(hist):
  if not isinstance(hist, list):
    return []
  cleaned = []
  for item in hist:
    if isinstance(item, dict):
      snap = normalize_ai_memory(item)
      if has_ai_memory_content(snap):
        cleaned.append(snap)
  return cleaned[-AI_MEMORY_MAX_HISTORY:]


def normalize_character(c):
  if not isinstance(c, dict):
    return {
        "id": uuid.uuid4().hex[:8],
        "name": "",
        "desc": "",
        "shared_facts": [],
        "active": True,
        "ai_memory": make_empty_ai_memory(),
        "ai_memory_history": [],
    }
  return {
      "id": c.get("id") or uuid.uuid4().hex[:8],
      "name": str(c.get("name", "") or "").strip(),
      "desc": str(c.get("desc", "") or "").strip(),
      "shared_facts": normalize_shared_facts(c.get("shared_facts")),
      "active": bool(c.get("active", True)),
      "ai_memory": normalize_ai_memory(c.get("ai_memory")),
      "ai_memory_history": normalize_ai_memory_history(
          c.get("ai_memory_history")
      ),
  }


def apply_ai_memory_to_character(
    char_obj, new_mem_dict, act_num, story_date=""
):
  """更新前のai_memoryをスナップショット退避してから安全に上書きする"""
  current_mem = normalize_ai_memory(char_obj.get("ai_memory"))
  incoming = normalize_ai_memory(new_mem_dict)
  incoming["updated_act"] = int(act_num)
  if story_date:
    incoming["updated_story_date"] = str(story_date).strip()
  elif not incoming["updated_story_date"]:
    incoming["updated_story_date"] = current_mem.get("updated_story_date", "")

  if not has_ai_memory_content(incoming):
    return False

  if (
      current_mem["impression"] == incoming["impression"]
      and current_mem["agenda"] == incoming["agenda"]
      and current_mem["anchors"] == incoming["anchors"]
  ):
    return False

  history = normalize_ai_memory_history(char_obj.get("ai_memory_history"))
  if has_ai_memory_content(current_mem):
    history.append(current_mem)
    history = history[-AI_MEMORY_MAX_HISTORY:]

  char_obj["ai_memory"] = incoming
  char_obj["ai_memory_history"] = history
  return True


def apply_shared_facts_to_character(char_obj, new_facts):
  """公開用の客観事実・約束メモを安全に更新する（空配列で誤消去しない）"""
  if new_facts is None:
    return False
  norm_new = normalize_shared_facts(new_facts)
  curr = normalize_shared_facts(char_obj.get("shared_facts"))
  if curr and not norm_new:
    return False
  if norm_new == curr:
    return False
  char_obj["shared_facts"] = norm_new
  return True


def rollback_character_ai_memory(char_obj):
  """スナップショット履歴から1つ前のai_memoryへ巻き戻す"""
  history = normalize_ai_memory_history(char_obj.get("ai_memory_history"))
  if not history:
    return False
  prev_mem = history.pop()
  char_obj["ai_memory"] = prev_mem
  char_obj["ai_memory_history"] = history
  return True


def clear_character_ai_memory(char_obj):
  """現在のai_memoryを履歴に退避した上で白紙に戻す"""
  current_mem = normalize_ai_memory(char_obj.get("ai_memory"))
  history = normalize_ai_memory_history(char_obj.get("ai_memory_history"))
  if has_ai_memory_content(current_mem):
    history.append(current_mem)
    history = history[-AI_MEMORY_MAX_HISTORY:]
  char_obj["ai_memory"] = make_empty_ai_memory()
  char_obj["ai_memory_history"] = history


def extract_json_object(raw_text):
  """LLM出力テキストから最初のJSONオブジェクトを堅牢にパースする"""
  if not raw_text:
    return None
  cleaned = raw_text.strip()
  cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
  cleaned = re.sub(r"\s*```$", "", cleaned)
  try:
    obj = json.loads(cleaned)
    return obj if isinstance(obj, dict) else None
  except Exception:
    pass
  start = cleaned.find("{")
  end = cleaned.rfind("}")
  if start != -1 and end > start:
    try:
      obj = json.loads(cleaned[start : end + 1])
      return obj if isinstance(obj, dict) else None
    except Exception:
      pass
  return None


def extract_story_time_span(raw_messages, act_summary=""):
  """幕の生ログ（および要約）から作中開始日時と終了日時を抽出する"""
  found_dates = []
  date_line_re = re.compile(
      r"^[・\-\*\s]*(?:最終時点の)?日時[：:]\s*(.+)$", re.MULTILINE
  )
  for m in raw_messages or []:
    if m.get("role") != "assistant":
      continue
    content = str(m.get("content", "") or "")
    head = "\n".join(content.splitlines()[:6])
    match = date_line_re.search(head)
    if match:
      val = match.group(1).strip()
      if val:
        found_dates.append(val)

  if not found_dates and act_summary:
    match = date_line_re.search(str(act_summary))
    if match:
      val = match.group(1).strip()
      if val:
        found_dates.append(val)

  if not found_dates:
    return "", ""
  return found_dates[0], found_dates[-1]


def compute_shared_name_parts(characters):
  """2人以上の登録キャラで重複する姓・パーツ（例：スカーレット、古明地）を検出する"""
  part_owners = {}
  for c in characters:
    name = str(c.get("name", "") or "").strip()
    if not name:
      continue
    owner_key = c.get("id") or name
    parts = set()
    for seg in re.split(r"[・\s　（）()【】]+", name):
      seg = seg.strip()
      if len(seg) >= 2:
        parts.add(seg)
      for chunk in re.findall(r"[一-龥々]+|[ァ-ヶー]+|[ぁ-ん]+", seg):
        if len(chunk) >= 2:
          parts.add(chunk)
        if re.fullmatch(r"[一-龥々]{4,}", chunk):
          parts.add(chunk[:2])
    for p in parts:
      part_owners.setdefault(p, set()).add(owner_key)
  return {p for p, owners in part_owners.items() if len(owners) >= 2}


def extract_character_name_terms(char_obj, shared_parts, corpus_text=""):
  """キャラ名とdescから(強一致トークン集合, 1文字名候補集合)を自動生成する"""
  name = str(char_obj.get("name", "") or "").strip()
  desc = str(char_obj.get("desc", "") or "").strip()
  strong_tokens = set()
  single_char_given = set()

  if name:
    strong_tokens.add(name)

  segs = [
      s.strip() for s in re.split(r"[・\s　（）()【】]+", name) if s.strip()
  ]
  for seg in segs:
    if seg in shared_parts:
      continue
    if len(seg) >= 2:
      strong_tokens.add(seg)
    for chunk in re.findall(r"[一-龥々]+|[ァ-ヶー]+|[ぁ-ん]+", seg):
      if chunk in shared_parts:
        continue
      if len(chunk) >= 2:
        strong_tokens.add(chunk)
      if re.fullmatch(r"[一-龥々]{4,}", chunk):
        for cand in (chunk[:2], chunk[-2:]):
          if cand not in shared_parts:
            strong_tokens.add(cand)
        if len(chunk) == 4:
          if chunk[:3] not in shared_parts:
            strong_tokens.add(chunk[:3])
          if chunk[2] in ("丸",):
            single_char_given.add(chunk[-1])
        elif len(chunk) >= 5:
          if chunk[-3:] not in shared_parts:
            strong_tokens.add(chunk[-3:])
          if chunk[:3] not in shared_parts:
            strong_tokens.add(chunk[:3])
      elif re.fullmatch(r"[一-龥々]{3}", chunk):
        head2, tail2 = chunk[:2], chunk[-2:]
        if head2 not in shared_parts:
          strong_tokens.add(head2)
        if tail2 not in shared_parts:
          strong_tokens.add(tail2)
        check_text = f"{desc}\n{corpus_text}".replace(chunk, "")
        if tail2 not in check_text:
          single_char_given.add(chunk[-1])

  for m in re.finditer(
      r"真斉からは「?([^」\s、。]+?)(?:さん|ちゃん|様|くん)?」?と呼ばれ",
      desc,
  ):
    nick = m.group(1).strip()
    if (
        len(nick) >= 2
        and nick not in shared_parts
        and nick not in STOP_SHORT_WORDS
    ):
      strong_tokens.add(nick)

  strong_tokens = {
      t
      for t in strong_tokens
      if len(t) >= 2 and t not in STOP_SHORT_WORDS and t not in shared_parts
  }
  return strong_tokens, single_char_given


def build_character_match_regex(char_obj, shared_parts, corpus_text=""):
  """キャラの出現を誤爆少なく高精度に検出する正規表現を組み立てる"""
  strong_tokens, single_chars = extract_character_name_terms(
      char_obj, shared_parts, corpus_text
  )
  patterns = []
  for t in sorted(strong_tokens, key=len, reverse=True):
    esc = re.escape(t)
    if t == "博麗":
      patterns.append(rf"{esc}(?!神社|大結界|の巫女)")
    elif t == "守矢":
      patterns.append(rf"{esc}(?!神社)")
    else:
      patterns.append(esc)
  for ch in sorted(single_chars):
    patterns.append(
        rf"(?<![一-龥々ァ-ヶーの]){re.escape(ch)}"
        r"(?:「|（|\(|は|が|も|たち|さん|様|ちゃん"
        r"|と(?:の|確認|対|話|共)|から(?:は|の|も)|に(?:対|は|も|よ))"
    )
  if not patterns:
    return None
  return re.compile("|".join(patterns))


def find_mentioned_characters(characters, text_blob):
  """今回の幕のログや要約に登場・言及された登録済み（読込ON）キャラクターを抽出する"""
  if not text_blob:
    return []
  shared_parts = compute_shared_name_parts(characters)
  matched = []
  for c in characters:
    if not c.get("active", True):
      continue
    name = str(c.get("name", "") or "").strip()
    if not name:
      continue
    regex = build_character_match_regex(c, shared_parts, text_blob)
    if regex and regex.search(text_blob):
      matched.append(c)
  return matched


def is_duplicate_character_name(candidate_name, all_characters):
  """新規追加候補の名前が、既存キャラクター（読込OFF含む）と重複していないか判定する"""
  cand = str(candidate_name or "").strip()
  if not cand or len(cand) < 2:
    return True
  if cand in STOP_SHORT_WORDS or "真斉" in cand:
    return True

  cand_norm = re.sub(r"[・\s　（）()【】]+", "", cand).lower()
  shared_parts = compute_shared_name_parts(all_characters)

  for existing in all_characters:
    ex_name = str(existing.get("name", "") or "").strip()
    if not ex_name:
      continue
    ex_norm = re.sub(r"[・\s　（）()【】]+", "", ex_name).lower()
    if cand_norm == ex_norm or cand_norm in ex_norm or ex_norm in cand_norm:
      return True
    strong_tokens, _ = extract_character_name_terms(existing, shared_parts, cand)
    if any(tok == cand for tok in strong_tokens):
      return True
  return False


def rank_relevant_acts_for_character(
    char_obj,
    all_characters,
    summaries,
    current_act,
    current_act_text="",
):
  """対象キャラが登場している幕番号を『主要登場幕（新しい順）→軽微登場幕（新しい順）』で返す"""
  shared_parts = compute_shared_name_parts(all_characters)
  corpus = "\n".join(summaries) + "\n" + (current_act_text or "")
  regex = build_character_match_regex(char_obj, shared_parts, corpus)
  if regex is None:
    return []

  act_counts = []
  for idx, s in enumerate(summaries, start=1):
    cnt = len(regex.findall(s))
    if cnt > 0:
      act_counts.append((idx, cnt))

  if current_act_text:
    curr_cnt = len(regex.findall(current_act_text))
    if curr_cnt > 0:
      act_counts.append((int(current_act), curr_cnt))

  if not act_counts:
    return []

  major_desc = [a for a, cnt in reversed(act_counts) if cnt >= 2]
  minor_desc = [a for a, cnt in reversed(act_counts) if cnt == 1]
  return major_desc + minor_desc


def select_char_act_logs(ranked_acts, act_logs_map, max_acts=2):
  """優先順位付き候補リストから、実際に生ログが存在する幕を最大max_acts件選んで時系列で返す"""
  limit = max(0, int(max_acts))
  if limit == 0 or not ranked_acts:
    return [], ""
  chosen = []
  for a_num in ranked_acts:
    txt = (act_logs_map.get(a_num) or "").strip()
    if txt:
      chosen.append(a_num)
      if len(chosen) >= limit:
        break
  chosen.sort()
  combined = "\n\n".join([act_logs_map[a] for a in chosen])
  return chosen, combined


def call_helium_json(
    gemini_client, calc_usage_cost_fn, prompt, thinking_level="medium"
):
  """gemini-heliumでJSON応答を取得し、(parsed_dict, cost_jpy, error_str) を返す"""
  try:
    resp = gemini_client.models.generate_content(
        model="gemini-helium",
        contents=prompt,
        config=types.GenerateContentConfig(
            safety_settings=CUSTOM_SAFETY_SETTINGS,
            thinking_config=types.ThinkingConfig(thinking_level=thinking_level),
            response_mime_type="application/json",
        ),
    )
    cost_jpy, _, _, _, _ = calc_usage_cost_fn(
        getattr(resp, "usage_metadata", None), "gemini-helium"
    )
    raw_text = resp.text.strip() if getattr(resp, "text", None) else ""
    if not raw_text or is_refusal_response(raw_text):
      return None, cost_jpy, "AI応答が空または辞退されました"
    parsed = extract_json_object(raw_text)
    if parsed is None:
      return None, cost_jpy, "JSON形式の解析に失敗しました"
    return parsed, cost_jpy, None
  except Exception as e:
    return None, 0.0, f"{type(e).__name__}: {str(e)[:160]}"


def update_characters_ai_memory_for_act(
    gemini_client,
    calc_usage_cost_fn,
    act_num,
    raw_messages,
    act_summary,
    characters,
    world_text="",
):
  """幕締め時に裏で (1)登場キャラの内面＆公開事実更新 (2)新規対面キャラの原作準拠枠生成 (3)視界外キャラの裏時間進行を行う"""
  if not raw_messages:
    return 0, 0.0, None

  conversation_text = "\n".join(
      [
          f"{m.get('role', '')}: {sanitize_for_api(m.get('content', ''))}"
          for m in raw_messages
      ]
  )
  safe_summary = sanitize_for_api(act_summary or "")
  search_blob = f"{safe_summary}\n{conversation_text}"

  start_story_date, end_story_date = extract_story_time_span(
      raw_messages, safe_summary
  )
  if start_story_date and end_story_date and start_story_date != end_story_date:
    act_time_desc = f"{start_story_date} 〜 {end_story_date}"
  elif end_story_date:
    act_time_desc = end_story_date
  else:
    act_time_desc = "（生ログ本文の『・日時：』表記から読み取ること）"

  candidates = find_mentioned_characters(characters, search_blob)
  mentioned_ids = {c["id"] for c in candidates}
  char_by_id = {c["id"]: c for c in candidates}
  char_by_name = {c["name"].strip(): c for c in candidates}

  # 視界外（未登場）だが進行中の思惑・約束を持つ読込ONキャラを軽量リスト化
  offscreen_chars = []
  for c in characters:
    if not c.get("active", True):
      continue
    if c["id"] in mentioned_ids:
      continue
    mem = normalize_ai_memory(c.get("ai_memory"))
    facts = normalize_shared_facts(c.get("shared_facts"))
    if mem["agenda"] or facts:
      offscreen_chars.append(c)

  offscreen_by_id = {c["id"]: c for c in offscreen_chars}
  offscreen_by_name = {c["name"].strip(): c for c in offscreen_chars}

  all_registered_names = [
      str(c.get("name", "") or "").strip()
      for c in characters
      if str(c.get("name", "") or "").strip()
  ]

  profiles_payload = []
  for c in candidates:
    mem = normalize_ai_memory(c.get("ai_memory"))
    facts = normalize_shared_facts(c.get("shared_facts"))
    profiles_payload.append({
        "id": c["id"],
        "name": c["name"].strip(),
        "core": sanitize_for_api(c.get("desc", "")).strip(),
        "shared_facts": [sanitize_for_api(f) for f in facts],
        "current_memory": {
            "last_updated_story_date": mem.get("updated_story_date") or "（未記録）",
            "impression": sanitize_for_api(mem["impression"]),
            "agenda": sanitize_for_api(mem["agenda"]),
            "anchors": [sanitize_for_api(a) for a in mem["anchors"]],
        },
    })

  offscreen_payload = []
  for c in offscreen_chars[:28]:
    mem = normalize_ai_memory(c.get("ai_memory"))
    facts = normalize_shared_facts(c.get("shared_facts"))
    offscreen_payload.append({
        "id": c["id"],
        "name": c["name"].strip(),
        "last_updated_story_date": mem.get("updated_story_date") or "（未記録）",
        "shared_facts": [sanitize_for_api(f) for f in facts[:6]],
        "current_agenda": sanitize_for_api(mem["agenda"]),
        "current_impression": sanitize_for_api(mem["impression"]),
        "current_anchors": [sanitize_for_api(a) for a in mem["anchors"]],
    })

  world_hint = sanitize_for_api(world_text.strip())[:1400] if world_text else ""

  prompt = f"""あなたは東方Project二次創作長編群像劇『真斉幻想禄』の裏方記録官です。
第{act_num}幕のやり取りを踏まえ、以下3点の更新をJSON形式で出力してください。
(1) 登場・関与した既存キャラクターの内面メモリ（`ai_memory`）と公開客観事実メモ（`shared_facts`）の差分更新
(2) この幕で真斉と新たに対面した未登録キャラクターの自動枠作成（原作準拠の性格の芯を含む）
(3) 作中で十分な時間が経過していた場合のみ、真斉の視界の外で進行中の案件を持つ未登場キャラの小さな水面下進捗（`offscreen_updates`）

【最重要ルール：迎合バイアスの徹底排除】
1. **根拠のない好意・デレの禁止**：今回の幕のログに明確な裏付けがない「急な信頼」「勝手な好意・恋愛感情の補完」「安易な軟化」を固く禁じる。
2. **割り切れない本音を歓迎**：親愛や興味だけでなく、**警戒・呆れ・面白がり・利用価値・気まずさ・借りがある居心地の悪さ・人外としての格の違いや達観・距離を置きたい気分**など、生きた他者としてのリアルな感情をそのまま言語化すること。
3. **変化がなければ更新しない**：今回の幕で名前が出ただけ、あるいは心境・思惑・関係性・約束に特筆すべき動きがなかった既存キャラクターは、絶対に `updates` 配列に含めないこと（現状維持）。
4. **情報の非対称性の厳守**：そのキャラクター自身が今回の幕で実際に体験・目撃・伝聞したことだけを記録する。別場面の秘密や他人の心中を混ぜてはいけない。

【公開・客観事実＆約束メモ（shared_facts：最大{SHARED_FACTS_MAX_ITEMS}件・ネタバレ厳禁）】
5. `shared_facts` は設定画面でプレイヤー（真斉）が直接閲覧・編集できる「表の覚え書き」である。
   - **書いてよいもの**：真斉本人も劇中で知っている客観的事実、交わした約束・契約、共同製作したアイテム、預けた品、試合の勝敗や点数、稽古や商談の実績など。
   - **絶対に書いてはいけないもの**：キャラクターの感情・好意・評価・裏の企み・真斉の知らない秘密や裏進捗。
   - 今回の幕で新たな約束・実績・共有事項が生じた場合は追記・整理し、完了した約束は実績へ書き換えるか整理すること。既存項目に不要な削除はしないこと。変更がない場合は既存の `shared_facts` をそのまま返すか省略してよい。

【内面記憶（anchors：最大{AI_MEMORY_MAX_ANCHORS}件）の作中時間ベース忘却と熟成】
6. **幕数（ラリー数）ではなく「作中の経過日数・時間」を基準に判断すること**：
   - 各キャラの `last_updated_story_date` や記憶内の日時と、今回の幕の作中日時（{act_time_desc}）の差を見比べること。
   - 数十分〜数時間しか経っていない出来事は鮮明なままなので安易に忘れさせないこと。
   - 数日〜数週間以上が経過した場合や、約束が回収された・熱が冷めた場合は、上限{AI_MEMORY_MAX_ANCHORS}件に達していなくてもそのキャラの性格（飽きっぽい、面倒くさがり、執念深い、律儀など）を加味して自発的に忘れてよい。
   - 同系統の反復する交流は1行の重みある熟成記憶へ統合し、関係が浅い相手は1〜3件のまま無理に埋めないこと。

【未登録の新規キャラクター自動枠作成（new_characters）】
7. **厳格な追加条件（ノイズ厳禁）**：
   - 「登録済み全キャラクター一覧」に載っていない東方Project等の固有名詞キャラクターのうち、**今回の幕で実際に姿を現す・会話する・書状や夢で直接接触するなど、真斉と直接的な接点を持った人物のみ**を追加すること。
   - 会話や噂話の中に名前が出ただけの未対面キャラ、名無しの里人・モブ妖怪・使い魔は絶対に追加しないこと。該当がなければ必ず空配列 `[]` にすること。
   - **`core_profile`（手動設定欄の初期テキスト・120〜180文字目安）**：プレイヤーが原作性格に詳しくなくてもキャラがブレないよう、**東方Project原作準拠の「種族・所属・立場」「一人称・口調や喋り方のクセ」「思考の判断基準」「絶対に譲らない矜持（負のガードレール）」「呼び方（分かれば）」**を客観的に記すこと。**真斉への感情・好意・評価は一切書かないこと**。
   - **`shared_facts`**：初対面で真斉と共有した客観事実や約束だけ（1〜2件）。
   - **`impression` / `agenda` / `anchors`**：初対面の率直な本音・思惑・記憶（ブラインド格納）。

【視界の外の「生きた時間」（offscreen_updates：最大3名・慎重運用）】
8. 今回の幕に登場していない待機キャラ（`offscreen_candidates`）について、作中で**数時間〜1日以上の十分な時間経過（特に日付の跨ぎや朝夕の推移）**がある場合のみ、真斉の視界の外で当事者間だけで自然に進行しているはずの水面下の動き（例：結界術式の検証や書状のやり取り、次期興行・商談に向けた準備、音沙汰のない相手への小さな待ちぼうけ等）を、最大3名まで `offscreen_updates` として静かに更新してよい。
   - **厳守ガードレール**：
     - 1幕が30分〜2時間程度しか進んでいない場合や、特に動く根拠が薄い場合は必ず空配列 `[]` にすること。
     - 真斉のいない裏で**勝手に大事件を起こしたり、真斉との約束や重要イベントを無断で完結させたりすることは厳禁**。あくまで「準備が一歩進んだ」「当事者間で文をやり取りした」「少し日が空いて気になり始めた」程度の現実的で地味な進捗に留めること。
     - 裏での動きはブラインドの内面（`impression` / `agenda` / `anchors`）のみ更新し、表の `shared_facts` には絶対に含めないこと。

【文字量と文体】
- `impression`：今の真斉に対する率直な印象・距離感（60〜120文字目安）
- `agenda`：今ひそかに抱えている思惑・関心事・水面下で進めている動き（60〜140文字目安）
- `anchors`：記憶・貸し借り・未回収の約束（文字列の配列、最大{AI_MEMORY_MAX_ANCHORS}件、各30〜80文字目安）

【出力JSONスキーマ（これ以外のキーや説明文は出力しないこと）】
{{
  "act_end_story_date": "この幕の終了時点の作中日時（例：如月八日 10:15）",
  "updates": [
    {{
      "id": "候補キャラクターのid",
      "name": "キャラクター名",
      "shared_facts": ["真斉と共有している客観事実・約束（ネタバレなし）"],
      "impression": "...",
      "agenda": "...",
      "anchors": ["...", "..."]
    }}
  ],
  "new_characters": [
    {{
      "name": "新規キャラクターの正式名称",
      "core_profile": "原作準拠の種族・立場・一人称/口調・判断基準・譲らない矜持（感情バイアスゼロ）",
      "shared_facts": ["初対面の客観事実や約束"],
      "impression": "...",
      "agenda": "...",
      "anchors": ["..."]
    }}
  ],
  "offscreen_updates": [
    {{
      "id": "待機キャラクターのid",
      "name": "キャラクター名",
      "impression": "...",
      "agenda": "...",
      "anchors": ["...", "..."]
    }}
  ]
}}

【今回の幕の作中日時レンジ】
{act_time_desc}

【世界観の前提（抜粋）】
{world_hint}

【登録済み全キャラクター一覧（重複追加厳禁）】
{json.dumps(all_registered_names, ensure_ascii=False)}

【今回評価する登場キャラクター（現在の公開事実＆内面メモリ）】
{json.dumps(profiles_payload, ensure_ascii=False, indent=2)}

【視界外の待機キャラクター（進行中の約束・思惑がある人物のみ抜粋）】
{json.dumps(offscreen_payload, ensure_ascii=False, indent=2)}

【第{act_num}幕の要約】
{safe_summary}

【第{act_num}幕の生ログ】
{conversation_text}
"""

  parsed, cost_jpy, err = call_helium_json(
      gemini_client, calc_usage_cost_fn, prompt, thinking_level="medium"
  )
  if err or not parsed:
    return 0, cost_jpy, err

  resolved_story_date = (
      str(parsed.get("act_end_story_date", "") or "").strip() or end_story_date
  )

  updated_count = 0

  # 1. 登場キャラの差分更新（ai_memory + shared_facts）
  updates = parsed.get("updates", [])
  if isinstance(updates, list):
    for item in updates:
      if not isinstance(item, dict):
        continue
      cid = str(item.get("id", "") or "").strip()
      cname = str(item.get("name", "") or "").strip()
      target_char = char_by_id.get(cid) or char_by_name.get(cname)
      if not target_char:
        continue
      mem_changed = apply_ai_memory_to_character(
          target_char, item, act_num, story_date=resolved_story_date
      )
      facts_changed = False
      if "shared_facts" in item:
        facts_changed = apply_shared_facts_to_character(
            target_char, item.get("shared_facts")
        )
      if mem_changed or facts_changed:
        updated_count += 1

  # 2. 未登録の新規対面キャラクターの自動枠作成（原作準拠core + shared_facts + ai_memory）
  new_chars = parsed.get("new_characters", [])
  if isinstance(new_chars, list):
    for item in new_chars[:5]:
      if not isinstance(item, dict):
        continue
      new_name = str(item.get("name", "") or "").strip()
      if is_duplicate_character_name(new_name, characters):
        continue
      core_profile = str(
          item.get("core_profile") or item.get("core_fact") or ""
      ).strip()
      shared_facts = normalize_shared_facts(item.get("shared_facts"))
      mem = normalize_ai_memory(item)
      mem["updated_act"] = int(act_num)
      mem["updated_story_date"] = resolved_story_date
      if not has_ai_memory_content(mem):
        continue
      new_entry = normalize_character({
          "id": uuid.uuid4().hex[:8],
          "name": new_name,
          "desc": core_profile,
          "shared_facts": shared_facts,
          "active": True,
          "ai_memory": mem,
          "ai_memory_history": [],
      })
      characters.append(new_entry)
      updated_count += 1

  # 3. 視界外キャラの裏時間進行（最大3名・ai_memoryのみ更新、shared_factsは絶対触らない）
  offscreen_updates = parsed.get("offscreen_updates", [])
  if isinstance(offscreen_updates, list):
    for item in offscreen_updates[:3]:
      if not isinstance(item, dict):
        continue
      cid = str(item.get("id", "") or "").strip()
      cname = str(item.get("name", "") or "").strip()
      target_char = offscreen_by_id.get(cid) or offscreen_by_name.get(cname)
      if not target_char:
        continue
      if apply_ai_memory_to_character(
          target_char, item, act_num, story_date=resolved_story_date
      ):
        updated_count += 1

  return updated_count, cost_jpy, None


def extract_shared_facts_batch(
    gemini_client,
    calc_usage_cost_fn,
    target_chars,
    summaries,
    world_text,
    current_act,
):
  """全幕要約から複数キャラ分の『公開・客観事実＆約束メモ（shared_facts）』だけをネタバレなしで一括抽出する"""
  if not target_chars:
    return {}, 0.0, None

  summaries_lines = []
  for idx, s in enumerate(summaries, start=1):
    summaries_lines.append(f"[第{idx}幕]\n{sanitize_for_api(s).strip()}")
  all_summaries_text = (
      "\n---\n".join(summaries_lines)
      if summaries_lines
      else "（要約はまだありません）"
  )
  world_hint = sanitize_for_api(world_text.strip())[:1800] if world_text else ""

  char_specs = [
      {
          "id": c["id"],
          "name": c["name"].strip(),
          "core_note": sanitize_for_api(c.get("desc", "")).strip(),
          "existing_shared_facts": normalize_shared_facts(c.get("shared_facts")),
      }
      for c in target_chars
  ]

  prompt = f"""あなたは東方Project二次創作長編群像劇『真斉幻想禄』の書記官です。
全幕の要約（第1〜{max(1, len(summaries))}幕）をもとに、指定された各キャラクターについて、主人公・真斉と共有している**「公開・客観事実＆約束メモ（shared_facts）」**だけを正確に抽出・整理してください。

【最重要ルール：完全ネタバレなし・客観事実のみ】
1. **書いてよいもの（真斉本人も知っている確定事項）**：
   - 共同製作・譲渡・預かりしたアイテムや技術（例：『ストラト・アーク』製作、魔力ノイズ玉、空間固定術式の巻物、連絡用の符など）
   - 交わした約束・契約・誓約（例：将棋の約束、不侵の誓約、人里お忍び聞き込み、特等席とお茶菓子の条件、再稽古の約束など）
   - 確定した客観実績・出来事（例：模擬戦の勝敗と持ち点、稽古の指南、商談の合意、命を救った経緯など）
2. **絶対に書いてはいけないもの**：
   - キャラクターの感情・好意・嫉妬・評価・距離感（「密かに想う」「高く評価」「警戒している」等）
   - 本人だけが胸の内に秘めている企みや裏の思惑
   - 真斉本人が劇中でまだ知らされていない秘密（他者の裏事情など）
3. **文字量と件数**：
   - 各キャラ 1〜6件程度（最大{SHARED_FACTS_MAX_ITEMS}件）、1件あたり25〜70文字の簡潔な箇条書き。
   - 関係が浅いキャラは1〜2件で十分。要約に根拠のない事実は絶対に捏造しないこと。

【出力JSONスキーマ（これ以外のキーや説明文は出力しないこと）】
{{
  "characters": [
    {{
      "id": "対象キャラクターのid",
      "name": "キャラクター名",
      "shared_facts": ["...", "..."]
    }}
  ]
}}

【世界観の前提】
{world_hint}

【これまでの歴史（全幕の要約）】
{all_summaries_text}

【今回の抽出対象キャラクター】
{json.dumps(char_specs, ensure_ascii=False, indent=2)}
"""

  parsed, cost_jpy, err = call_helium_json(
      gemini_client, calc_usage_cost_fn, prompt, thinking_level="low"
  )
  if err or not parsed:
    return {}, cost_jpy, err

  items = parsed.get("characters", [])
  if not isinstance(items, list):
    return {}, cost_jpy, "characters配列が見つかりませんでした"

  by_id = {c["id"]: c for c in target_chars}
  by_name = {c["name"].strip(): c for c in target_chars}
  results = {}
  for item in items:
    if not isinstance(item, dict):
      continue
    cid = str(item.get("id", "") or "").strip()
    cname = str(item.get("name", "") or "").strip()
    matched = by_id.get(cid) or by_name.get(cname)
    if matched:
      facts = normalize_shared_facts(item.get("shared_facts"))
      if facts:
        results[matched["id"]] = facts
  return results, cost_jpy, None


def build_bootstrap_shared_prefix(summaries, world_text, current_act):
  """初回生成で全キャラ共通の先頭固定ブロックを作成（暗黙キャッシュ95%OFFを最大化）"""
  summaries_lines = []
  for idx, s in enumerate(summaries, start=1):
    summaries_lines.append(f"[第{idx}幕]\n{sanitize_for_api(s).strip()}")
  all_summaries_text = (
      "\n---\n".join(summaries_lines)
      if summaries_lines
      else "（要約はまだありません）"
  )
  world_hint = sanitize_for_api(world_text.strip())[:1800] if world_text else ""

  return f"""あなたは東方Project二次創作長編群像劇『真斉幻想禄』の裏方記録官です。
これまでの歴史（全幕の要約）と、対象キャラクターが登場した主要幕の生ログをもとに、対象キャラクターの「現在の内面メモリ（ai_memory）」と「公開・客観事実＆約束メモ（shared_facts）」を初回構築してください。

【最重要ルール：バイアス除去とハイブリッド統合】
1. **手動メモの感情記述を鵜呑みにしない**：`reference_manual_note` は従来の人間側メモであり、書き手の願望やバイアスが混じっている可能性がある。種族・陣営・基本性格や客観的事実の参考にはしてよいが、**『真斉への感情・距離感・思惑』は必ず全幕要約と登場幕の生ログにおける実際のやり取りを最優先して、キャラクター本人の視点から再構築すること**。
2. **迎合バイアスの禁止**：安易に「真斉を信頼している」「好意を抱いている」と美化しない。警戒・呆れ・面白がり・利用価値・気まずさ・人外としての余裕や格の違い・無関心など、割り切れない本音をリアルに書くこと。
3. **現在の時点での温度感を重視**：過去の古い距離感のまま止めず、現在（第{current_act}幕時点）における関係性の着地点と今の関心事・企みを中心に据えること。しばらく出番が空いているキャラは「最後に接点があった時の印象と、その後の距離感」として自然に記録すること。
4. **情報の非対称性の厳守**：そのキャラ本人が劇中で実際に体験・見聞・伝聞したことだけを記録し、他者の秘密や別の場所での出来事を混ぜないこと。
5. **形式と文字量**：
   - `shared_facts`：真斉本人も知っている客観的事実・約束・アイテム・実績のみ（文字列配列、1〜6件目安、感情や裏の企みは絶対に含めない）
   - `impression`：今の真斉に対する率直な印象・距離感（60〜120文字目安）
   - `agenda`：今ひそかに抱えている思惑・関心事・企み（60〜120文字目安）
   - `anchors`：忘れられない出来事・貸し借り・未回収の約束（文字列配列、最大{AI_MEMORY_MAX_ANCHORS}件、各30〜80文字目安。関係の深さに応じて1〜6件程度に自然に収め、無理に枠を埋めない）
   - `updated_story_date`：そのキャラが最後に登場・関与した作中日時（分かれば例：如月七日 16:00、不明なら空文字）

【出力JSONスキーマ（これ以外のキーや説明文は出力しないこと）】
{{
  "id": "対象キャラクターのid",
  "name": "キャラクター名",
  "updated_story_date": "作中日時",
  "shared_facts": ["...", "..."],
  "impression": "...",
  "agenda": "...",
  "anchors": ["...", "..."]
}}

【世界観の前提】
{world_hint}

【これまでの歴史（全幕の要約）】
{all_summaries_text}
"""


def bootstrap_single_character_ai_memory(
    gemini_client,
    calc_usage_cost_fn,
    shared_prefix,
    char_obj,
    char_logs_text,
    used_acts,
    current_act,
):
  """キャッシュ最適化プレフィックス＋そのキャラ専用登場幕生ログで1人分の初回ai_memoryを構築する"""
  char_spec = {
      "id": char_obj["id"],
      "name": char_obj["name"].strip(),
      "reference_manual_note": sanitize_for_api(
          char_obj.get("desc", "")
      ).strip(),
  }
  acts_label = (
      "・".join([f"第{a}幕" for a in used_acts])
      if used_acts
      else "該当する保存済み生ログなし（全幕要約のみ参照）"
  )

  prompt = (
      shared_prefix
      + f"""
【今回の初回構築対象キャラクター】
{json.dumps(char_spec, ensure_ascii=False, indent=2)}

【このキャラクターが登場した主要幕の生ログ（自動抽出：{acts_label}）】
{char_logs_text if char_logs_text else "（該当幕の生ログは未保存のため、全幕の要約から温度感と関係性を再構築してください）"}
"""
  )

  parsed, cost_jpy, err = call_helium_json(
      gemini_client, calc_usage_cost_fn, prompt, thinking_level="medium"
  )
  if err or not parsed:
    return None, [], cost_jpy, err

  if (
      "memories" in parsed
      and isinstance(parsed["memories"], list)
      and parsed["memories"]
  ):
    parsed = parsed["memories"][0]

  mem = normalize_ai_memory(parsed)
  mem["updated_act"] = int(current_act)
  facts = normalize_shared_facts(parsed.get("shared_facts"))
  if not has_ai_memory_content(mem):
    return None, facts, cost_jpy, "生成結果が空でした"
  return mem, facts, cost_jpy, None


def render_character_ai_memory_box(char_obj, sync_and_save_fn):
  """キャラカード内のブラインド（ネタバレ防止）AI自律内面メモリUIを描画する"""
  cid = char_obj["id"]
  mem = normalize_ai_memory(char_obj.get("ai_memory"))
  hist = normalize_ai_memory_history(char_obj.get("ai_memory_history"))
  has_mem = has_ai_memory_content(mem)
  date_suffix = (
      f"・{mem['updated_story_date']}" if mem.get("updated_story_date") else ""
  )
  status_badge = (
      f"蓄積あり（最終更新: 第{mem['updated_act']}幕{date_suffix} / 記憶{len(mem['anchors'])}枠 / 履歴{len(hist)}件）"
      if has_mem
      else "未生成（次の幕締め、または下の初回生成ツールで自動構築）"
  )
  with st.expander(
      f"🔒 AI自律内面メモリ（ネタバレ防止・非公開） — {status_badge}",
      expanded=False,
  ):
    reveal_key = f"reveal_ai_mem_{cid}"
    is_revealed = st.checkbox(
        "👁️ 封印を解いて中身を確認・緊急操作する（ネタバレ注意）",
        value=st.session_state.ai_memory_reveal_states.get(cid, False),
        key=reveal_key,
    )
    st.session_state.ai_memory_reveal_states[cid] = is_revealed

    if not is_revealed:
      st.caption(
          "本物の他者として向き合うため、通常はここを閉じたままプレイするのがおすすめです。"
          "挙動に違和感が出た時だけ封印を解いて確認・巻き戻しができます。"
      )
    else:
      if has_mem:
        st.markdown(
            f"**現在の印象・距離感**\n> {mem['impression'] or '（なし）'}\n\n"
            f"**秘めた思惑・関心（裏の動き含む）**\n> {mem['agenda'] or '（なし）'}"
        )
        if mem["anchors"]:
          anchors_md = "\n".join([f"- {a}" for a in mem["anchors"]])
          st.markdown(
              f"**忘れられない記憶・貸し借り（{len(mem['anchors'])}/{AI_MEMORY_MAX_ANCHORS}枠）**\n{anchors_md}"
          )
        else:
          st.markdown("**忘れられない記憶・貸し借り**\n- （なし）")
      else:
        st.info("まだAI自律内面メモリは生成されていません。")

      act_c1, act_c2 = st.columns(2)
      with act_c1:
        if st.button(
            f"⏪ 1つ前へ巻き戻す（履歴: {len(hist)}件）",
            key=f"rb_aimem_{cid}",
            disabled=(len(hist) == 0),
            use_container_width=True,
        ):
          if rollback_character_ai_memory(char_obj):
            ok_rb, err_rb = sync_and_save_fn()
            if ok_rb:
              st.toast(
                  f"⏪ {char_obj['name']} のAI内面メモリを1つ前へ巻き戻しました"
              )
              st.rerun()
            else:
              st.error(f"⚠️ 巻き戻しの保存に失敗しました: {err_rb}")
      with act_c2:
        if st.button(
            "🗑️ このキャラのAI内面を白紙に戻す",
            key=f"clr_aimem_{cid}",
            disabled=(not has_mem),
            use_container_width=True,
        ):
          clear_character_ai_memory(char_obj)
          ok_clr, err_clr = sync_and_save_fn()
          if ok_clr:
            st.toast(
                f"🗑️ {char_obj['name']} のAI内面メモリを白紙に戻しました（直前状態は履歴に退避済み）"
            )
            st.rerun()
          else:
            st.error(f"⚠️ クリアの保存に失敗しました: {err_clr}")


def _prepare_char_specific_logs(
    target_chars,
    all_characters,
    summaries,
    current_act,
    fetch_act_logs_fn,
    max_acts_per_char,
):
  """対象キャラごとに登場幕を自動探索し、必要な幕の生ログをまとめてDB取得する"""
  curr_map, curr_err = fetch_act_logs_fn([current_act])
  if curr_err:
    return None, None, curr_err
  curr_act_text = curr_map.get(current_act, "")

  ranked_by_cid = {}
  acts_to_fetch = set()
  prefetch_cap = max(0, int(max_acts_per_char)) + 2
  for c in target_chars:
    ranked = rank_relevant_acts_for_character(
        c, all_characters, summaries, current_act, curr_act_text
    )
    ranked_by_cid[c["id"]] = ranked
    if max_acts_per_char > 0:
      for a_num in ranked[:prefetch_cap]:
        if a_num != current_act:
          acts_to_fetch.add(a_num)

  act_logs_map = dict(curr_map)
  if acts_to_fetch:
    fetched_map, f_err = fetch_act_logs_fn(sorted(acts_to_fetch))
    if f_err:
      return None, None, f_err
    act_logs_map.update(fetched_map)

  return ranked_by_cid, act_logs_map, None


def render_bootstrap_tool(
    gemini_client,
    calc_usage_cost_fn,
    current_act,
    fetch_act_logs_fn,
    sync_and_save_fn,
):
  """設定画面最下部のツール群（公開事実メモ一括抽出 ＆ AI内面メモリ初回生成・検品）を描画する"""
  characters = st.session_state.characters
  total_char_count = len(characters)
  mem_filled_cnt = sum(
      1 for c in characters if has_ai_memory_content(c.get("ai_memory"))
  )
  facts_filled_cnt = sum(
      1 for c in characters if normalize_shared_facts(c.get("shared_facts"))
  )

  last_notice = st.session_state.pop("bootstrap_last_notice", None)
  if last_notice:
    st.success(last_notice)

  active_candidates = [
      c
      for c in characters
      if c.get("active", True) and c.get("name", "").strip()
  ]

  # ------------------------------------------------------------------
  # A. 公開・客観事実＆約束メモ（shared_facts）だけの一括自動抽出ツール
  # ------------------------------------------------------------------
  with st.expander(
      f"📋 公開・客観事実＆約束メモ 一括自動抽出（ネタバレなし / 記入済み: {facts_filled_cnt}/{total_char_count}人）",
      expanded=False,
  ):
    st.caption(
        "これまでの全幕要約から、真斉も知っている客観事実・共有アイテム・約束・実績だけを抽出し、"
        "各キャラの見えるメモ欄（shared_facts）へ一括保存します。既存のブラインド内面メモリ（ai_memory）には一切触れません。"
    )
    overwrite_facts = st.checkbox(
        "すでに公開メモが入っているキャラも再抽出して上書きする",
        value=False,
        key="extract_facts_overwrite_checkbox",
    )
    facts_targets = [
        c
        for c in active_candidates
        if overwrite_facts or not normalize_shared_facts(c.get("shared_facts"))
    ]
    st.caption(
        f"対象: AI読込ONのうち **{len(facts_targets)}人**（12人ずつまとめて抽出するため低コスト・目安約15〜30円）"
    )
    if st.button(
        f"📋 対象 {len(facts_targets)} 人の公開事実・約束メモを一括抽出＆保存",
        key="btn_extract_shared_facts_all",
        type="primary",
        disabled=(len(facts_targets) == 0),
        use_container_width=True,
    ):
      prog = st.progress(0.0, text="全幕要約から公開事実・約束メモを抽出中...")
      batch_size = 12
      total_f = len(facts_targets)
      total_cost = 0.0
      applied_f = 0
      failed_f = []
      char_lookup = {c["id"]: c for c in characters}

      for start_i in range(0, total_f, batch_size):
        chunk = facts_targets[start_i : start_i + batch_size]
        prog.progress(
            start_i / max(1, total_f),
            text=f"公開事実・約束メモ抽出中... ({start_i}/{total_f}人 完了)",
        )
        res_map, b_cost, b_err = extract_shared_facts_batch(
            gemini_client,
            calc_usage_cost_fn,
            chunk,
            st.session_state.summaries,
            st.session_state.world_text,
            current_act,
        )
        total_cost += b_cost
        if b_err:
          failed_f.append(b_err)
        else:
          for cid, facts in res_map.items():
            if cid in char_lookup:
              if apply_shared_facts_to_character(char_lookup[cid], facts):
                applied_f += 1

      prog.progress(0.95, text="Supabaseへ保存中...")
      ok_f, err_f = sync_and_save_fn()
      prog.empty()
      if ok_f:
        msg = (
            f"📋 {applied_f}人の公開・客観事実＆約束メモを抽出＆保存しました"
            f"（目安コスト: 約 {total_cost:.2f} 円）"
        )
        if failed_f:
          msg += f" ※一部失敗: {failed_f[0]}"
        st.session_state.bootstrap_last_notice = msg
        st.rerun()
      else:
        st.error(f"⚠️ 抽出は完了しましたがDB保存に失敗しました: {err_f}")

  # ------------------------------------------------------------------
  # B. AI自律内面メモリ 初回生成・検品ツール
  # ------------------------------------------------------------------
  with st.expander(
      f"🧪 AI自律メモリ 初回生成・検品ツール（キャラ別登場幕 自動参照 / 生成済み: {mem_filled_cnt}/{total_char_count}人）",
      expanded=False,
  ):
    st.caption(
        "これまでの『全幕の要約』に加えて、各キャラが実際に登場した最新の主要幕を自動探索し、"
        "その幕の生ログだけをピンポイントで読み込んで本音を初回構築します。"
        "全幕要約を先頭に固定するため、人数が増えても暗黙キャッシュが効いて低コストで回せます。"
    )
    boot_acts_per_char = st.slider(
        "各キャラにつき自動参照する登場幕の生ログ数",
        min_value=0,
        max_value=5,
        value=2,
        key="bootstrap_acts_per_char_slider",
        help="各キャラが直近でしっかり登場した幕を自動で特定して生ログを参照します（2幕が精度とコストの最適バランス・0なら全幕要約のみ）。",
    )

    cand_label_map = {f"{c['name']} ({c['id']})": c for c in active_candidates}

    st.markdown("#### 1. テスト検品（1〜3人だけプレビュー生成してバイアス確認）")
    test_selected_labels = st.multiselect(
        "検品するキャラクターを選択（1〜3人推奨）",
        options=list(cand_label_map.keys()),
        max_selections=3,
        key="bootstrap_test_multiselect",
    )
    if st.button(
        "🔍 選択キャラでテスト検品を生成（まだDBへ保存しません）",
        key="btn_bootstrap_test",
        disabled=(len(test_selected_labels) == 0),
        use_container_width=True,
    ):
      selected_objs = [cand_label_map[lbl] for lbl in test_selected_labels]
      with st.spinner("各キャラの登場幕を自動探索し、テスト検品を生成中..."):
        ranked_map, act_logs_map, prep_err = _prepare_char_specific_logs(
            selected_objs,
            characters,
            st.session_state.summaries,
            current_act,
            fetch_act_logs_fn,
            boot_acts_per_char,
        )
        if prep_err:
          st.error(f"⚠️ 登場幕の生ログ読み込みに失敗しました: {prep_err}")
        else:
          shared_prefix = build_bootstrap_shared_prefix(
              st.session_state.summaries,
              st.session_state.world_text,
              current_act,
          )
          gen_results = {}
          gen_facts = {}
          used_acts_info = {}
          total_cost = 0.0
          errors = []
          for c_obj in selected_objs:
            chosen_acts, c_logs = select_char_act_logs(
                ranked_map.get(c_obj["id"], []),
                act_logs_map,
                boot_acts_per_char,
            )
            mem, facts, c_cost, c_err = bootstrap_single_character_ai_memory(
                gemini_client,
                calc_usage_cost_fn,
                shared_prefix,
                c_obj,
                c_logs,
                chosen_acts,
                current_act,
            )
            total_cost += c_cost
            if c_err or not mem:
              errors.append(f"{c_obj['name']}: {c_err}")
            else:
              gen_results[c_obj["id"]] = mem
              gen_facts[c_obj["id"]] = facts
              used_acts_info[c_obj["id"]] = chosen_acts

          if errors and not gen_results:
            st.error(f"⚠️ テスト生成に失敗しました: {' / '.join(errors)}")
          else:
            if errors:
              st.warning(f"⚠️ 一部キャラの生成に失敗: {' / '.join(errors)}")
            st.session_state.bootstrap_preview_results = {
                "results": gen_results,
                "facts": gen_facts,
                "used_acts": used_acts_info,
                "cost": total_cost,
                "act": current_act,
            }

    if st.session_state.get("bootstrap_preview_results"):
      prev_data = st.session_state.bootstrap_preview_results
      st.info(
          f"検品プレビュー生成完了（目安コスト: 約 {prev_data['cost']:.2f} 円）"
          " — 迎合バイアスで全員デレていないか、文量や温度感を確認してください。"
      )
      char_lookup = {c["id"]: c for c in characters}
      used_acts_map = prev_data.get("used_acts", {})
      facts_map = prev_data.get("facts", {})
      for cid, mem in prev_data["results"].items():
        c_name = char_lookup.get(cid, {}).get("name", cid)
        ref_acts = used_acts_map.get(cid, [])
        ref_badge = (
            " / ".join([f"第{a}幕" for a in ref_acts])
            if ref_acts
            else "全幕要約のみ（生ログ該当なし）"
        )
        c_facts = facts_map.get(cid, [])
        with st.container(border=True):
          st.markdown(f"**{c_name}**　`自動参照生ログ: {ref_badge}`")
          if c_facts:
            st.markdown(
                "- **【公開】客観事実・約束**：" + " / ".join(c_facts)
            )
          st.markdown(f"- **印象・距離感**：{mem['impression']}")
          st.markdown(f"- **秘めた思惑**：{mem['agenda']}")
          if mem["anchors"]:
            st.markdown(
                "- **記憶・貸し借り**：" + " / ".join(mem["anchors"])
            )
      p_col1, p_col2 = st.columns(2)
      with p_col1:
        if st.button(
            "💾 この検品結果を反映して保存",
            key="btn_apply_bootstrap_preview",
            type="primary",
            use_container_width=True,
        ):
          applied_n = 0
          for cid, mem in prev_data["results"].items():
            if cid in char_lookup:
              ok_m = apply_ai_memory_to_character(
                  char_lookup[cid],
                  mem,
                  prev_data["act"],
                  story_date=mem.get("updated_story_date", ""),
              )
              ok_f = apply_shared_facts_to_character(
                  char_lookup[cid], facts_map.get(cid)
              )
              if ok_m or ok_f:
                applied_n += 1
          ok_ap, err_ap = sync_and_save_fn()
          if ok_ap:
            st.session_state.bootstrap_preview_results = None
            st.session_state.bootstrap_last_notice = (
                f"✨ {applied_n}人のAI内面メモリ＆公開事実を反映＆保存しました！"
            )
            st.rerun()
          else:
            st.error(f"⚠️ 保存に失敗しました: {err_ap}")
      with p_col2:
        if st.button(
            "✖️ プレビューを閉じる",
            key="btn_clear_bootstrap_preview",
            use_container_width=True,
        ):
          st.session_state.bootstrap_preview_results = None
          st.rerun()

    st.markdown("---")
    st.markdown("#### 2. 本番・全員一括生成（完全ブラインドでDB保存）")
    overwrite_existing = st.checkbox(
        "すでにAI内面メモリがあるキャラも上書き再生成する",
        value=False,
        key="bootstrap_overwrite_checkbox",
    )
    batch_targets = [
        c
        for c in active_candidates
        if overwrite_existing or not has_ai_memory_content(c.get("ai_memory"))
    ]
    st.caption(
        f"対象: AI読込ONのうち **{len(batch_targets)}人**"
        "（キャラごとに登場幕の生ログを自動ピンポイント参照し、中身を一切表示せずDBへ保存します）"
    )
    if st.button(
        f"🚀 対象 {len(batch_targets)} 人のAI内面をブラインド一括生成＆保存",
        key="btn_bootstrap_all_blind",
        type="primary",
        disabled=(len(batch_targets) == 0),
        use_container_width=True,
    ):
      prog = st.progress(0.0, text="各キャラの登場幕を探索・生ログを取得中...")
      ranked_map, act_logs_map, prep_err = _prepare_char_specific_logs(
          batch_targets,
          characters,
          st.session_state.summaries,
          current_act,
          fetch_act_logs_fn,
          boot_acts_per_char,
      )
      if prep_err:
        prog.empty()
        st.error(f"⚠️ 登場幕の生ログ読み込みに失敗しました: {prep_err}")
      else:
        shared_prefix = build_bootstrap_shared_prefix(
            st.session_state.summaries,
            st.session_state.world_text,
            current_act,
        )
        total_t = len(batch_targets)
        total_cost = 0.0
        applied_total = 0
        failed_chars = []
        char_lookup = {c["id"]: c for c in characters}

        for idx_c, c_obj in enumerate(batch_targets):
          prog.progress(
              idx_c / max(1, total_t),
              text=f"AI内面メモリ構築中... ({idx_c}/{total_t}人 完了)",
          )
          chosen_acts, c_logs = select_char_act_logs(
              ranked_map.get(c_obj["id"], []),
              act_logs_map,
              boot_acts_per_char,
          )
          mem, facts, c_cost, c_err = bootstrap_single_character_ai_memory(
              gemini_client,
              calc_usage_cost_fn,
              shared_prefix,
              c_obj,
              c_logs,
              chosen_acts,
              current_act,
          )
          total_cost += c_cost
          if c_err or not mem:
            failed_chars.append(f"{c_obj['name']}({c_err})")
          else:
            if c_obj["id"] in char_lookup:
              ok_m = apply_ai_memory_to_character(
                  char_lookup[c_obj["id"]],
                  mem,
                  current_act,
                  story_date=mem.get("updated_story_date", ""),
              )
              ok_f = apply_shared_facts_to_character(
                  char_lookup[c_obj["id"]], facts
              )
              if ok_m or ok_f:
                applied_total += 1

        prog.progress(0.96, text="Supabaseへブラインド保存中...")
        ok_all, err_all = sync_and_save_fn()
        prog.empty()
        if ok_all:
          msg = (
              f"🔒 {applied_total}人のAI内面メモリをブラインド生成＆保存しました"
              f"（目安コスト: 約 {total_cost:.2f} 円）"
          )
          if failed_chars:
            msg += f" ※一部失敗: {', '.join(failed_chars[:3])}"
          st.session_state.bootstrap_last_notice = msg
          st.rerun()
        else:
          st.error(f"⚠️ 生成は完了しましたがDB保存に失敗しました: {err_all}")
