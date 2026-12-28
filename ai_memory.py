"""幻想郷 真斉幻想禄：AI自律内面メモリ（データ管理・幕締め差分更新＆新規キャラ自動登録・ハイブリッド初回生成・ブラインドUI）"""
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
        "active": True,
        "ai_memory": make_empty_ai_memory(),
        "ai_memory_history": [],
    }
  return {
      "id": c.get("id") or uuid.uuid4().hex[:8],
      "name": str(c.get("name", "") or "").strip(),
      "desc": str(c.get("desc", "") or "").strip(),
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

  # 実質変化がない場合は履歴を汚さない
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
    # 先頭数行に書かれる日時行を優先して拾う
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
        # 共有姓（例：古明地）は誤爆防止のためさらに分解しない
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
          # 3文字姓+1文字名（例：射命丸文、飯綱丸龍）のみ1文字名候補に追加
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
        # 1+2型（紅美鈴、孫美天）か 2+1型（犬走椛、鍵山雛、菅牧典、八雲紫）かをデータから判定
        check_text = f"{desc}\n{corpus_text}".replace(chunk, "")
        if tail2 not in check_text:
          single_char_given.add(chunk[-1])

  # desc中の「真斉からは『〇〇(さん/ちゃん/様/くん)』と呼ばれる」から愛称を補助抽出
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
  # 主人公・汎用名詞の誤登録をブロック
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
  """幕締め時に裏で既存キャラのai_memory差分更新＋新規対面キャラの自動枠生成を行う"""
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
  char_by_id = {c["id"]: c for c in candidates}
  char_by_name = {c["name"].strip(): c for c in candidates}

  # 読込OFFも含めた全登録済みキャラ名一覧（新規追加の重複防止用）
  all_registered_names = [
      str(c.get("name", "") or "").strip()
      for c in characters
      if str(c.get("name", "") or "").strip()
  ]

  profiles_payload = []
  for c in candidates:
    mem = normalize_ai_memory(c.get("ai_memory"))
    profiles_payload.append({
        "id": c["id"],
        "name": c["name"].strip(),
        "core": sanitize_for_api(c.get("desc", "")).strip(),
        "current_memory": {
            "last_updated_story_date": mem.get("updated_story_date") or "（未記録）",
            "impression": sanitize_for_api(mem["impression"]),
            "agenda": sanitize_for_api(mem["agenda"]),
            "anchors": [sanitize_for_api(a) for a in mem["anchors"]],
        },
    })

  world_hint = sanitize_for_api(world_text.strip())[:1200] if world_text else ""

  prompt = f"""あなたは東方Project二次創作長編群像劇『真斉幻想禄』の裏方記録官です。
第{act_num}幕のやり取りを踏まえ、(1) 登場・関与した既存キャラクターの「内面メモリ（ai_memory）」の差分更新、および (2) この幕で真斉と新たに対面した未登録キャラクターの自動枠作成を行ってください。

【最重要ルール：迎合バイアスの徹底排除】
1. **根拠のない好意・デレの禁止**：今回の幕のログに明確な裏付けがない「急な信頼」「勝手な好意・恋愛感情の補完」「安易な軟化」を固く禁じる。
2. **割り切れない本音を歓迎**：親愛や興味だけでなく、**警戒・呆れ・面白がり・利用価値・気まずさ・借りがある居心地の悪さ・人外としての格の違いや達観・距離を置きたい気分**など、生きた他者としてのリアルな感情をそのまま言語化すること。
3. **変化がなければ更新しない**：今回の幕で名前が出ただけ、あるいは心境・思惑・関係性に特筆すべき動きがなかった既存キャラクターは、絶対に `updates` 配列に含めないこと（現状維持）。
4. **情報の非対称性の厳守**：そのキャラクター自身が今回の幕で実際に体験・目撃・伝聞したことだけを記録する。別場面の秘密や他人の心中を混ぜてはいけない。

【記憶（anchors：最大{AI_MEMORY_MAX_ANCHORS}件）の自律成長・作中時間ベースの忘却と熟成】
5. **幕数（ラリー数）ではなく「作中の経過日数・時間」を基準に判断すること**：
   - 1幕がわずか30分しか進まないこともあるため、必ず各キャラの `last_updated_story_date` や記憶内の日時と、今回の幕の作中日時（{act_time_desc}）の差を見比べること。
   - まだ数十分〜数時間しか経っていない出来事は鮮明なままなので、安易に忘れさせないこと。
   - 一方で、作中で数日〜数週間以上が経過している場合や、約束がすでに回収された・熱が冷めた場合は、**上限{AI_MEMORY_MAX_ANCHORS}件に達していなくても、そのキャラの性格（飽きっぽい、面倒くさがり、執念深い、律儀、無意識的など）を加味して自発的に忘れて（削除して）よい**。
6. **同系統の記憶は「熟成（統合）」させる**：
   - 同じ系統の反復する交流（例：何度も重ねた稽古、繰り返された商談や茶会など）は、毎回1枠ずつ増やすのではなく、既存の記憶と編み直して**1行の重みある熟成記憶へ統合**してよい。
   - 関係が浅い相手なら1〜3件のまま、濃い関わりを重ねた相手だけが自然と5〜{AI_MEMORY_MAX_ANCHORS}件の厚みへ育っていくのが理想であり、無理に枠を埋めないこと。

【未登録の新規キャラクター自動枠作成（new_characters）】
7. **厳格な追加条件（ノイズ厳禁）**：
   - 以下の「登録済み全キャラクター一覧」に載っていない東方Project等の固有名詞キャラクターのうち、**今回の幕で実際に姿を現す・会話する・書状や夢で直接接触するなど、真斉と直接的な接点を持った人物のみ**を `new_characters` に追加すること。
   - **会話や噂話の中に名前が出ただけの未対面キャラ、名無しの里人・モブ妖怪・使い魔は絶対に追加しないこと**。該当がなければ必ず空配列 `[]` にすること。
   - `core_fact`（手動設定欄の初期テキスト）には**感情・好意・評価を一切書かず**、「種族・所属・立場・呼び方（分かれば）・初対面の客観事実」だけを1〜2文（40〜90文字目安）で簡潔に記すこと。初対面の率直な感情や思惑はすべて `impression` / `agenda` / `anchors` に入れること。

【文字量と文体】
- `impression`：今の真斉に対する率直な印象・距離感（60〜120文字目安）
- `agenda`：今ひそかに抱えている思惑・関心事・企み（60〜120文字目安）
- `anchors`：記憶・貸し借り・未回収の約束（文字列の配列、最大{AI_MEMORY_MAX_ANCHORS}件、各30〜80文字目安）

【出力JSONスキーマ（これ以外のキーや説明文は出力しないこと）】
{{
  "act_end_story_date": "この幕の終了時点の作中日時（例：如月八日 10:15）",
  "updates": [
    {{
      "id": "候補キャラクターのid",
      "name": "キャラクター名",
      "impression": "...",
      "agenda": "...",
      "anchors": ["...", "..."]
    }}
  ],
  "new_characters": [
    {{
      "name": "新規キャラクターの正式名称",
      "core_fact": "種族・所属・立場・呼び方など最小限の客観事実のみ",
      "impression": "...",
      "agenda": "...",
      "anchors": ["..."]
    }}
  ]
}}

【今回の幕の作中日時レンジ】
{act_time_desc}

【世界観の前提（抜粋）】
{world_hint}

【登録済み全キャラクター一覧（重複追加厳禁）】
{json.dumps(all_registered_names, ensure_ascii=False)}

【今回評価する既存候補キャラクターと現在のメモリ】
{json.dumps(profiles_payload, ensure_ascii=False, indent=2)}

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

  # 1. 既存キャラクターの差分更新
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
      if apply_ai_memory_to_character(
          target_char, item, act_num, story_date=resolved_story_date
      ):
        updated_count += 1

  # 2. 未登録の新規対面キャラクターの自動枠作成（重複・暴走を二重ガード）
  new_chars = parsed.get("new_characters", [])
  if isinstance(new_chars, list):
    for item in new_chars[:5]:
      if not isinstance(item, dict):
        continue
      new_name = str(item.get("name", "") or "").strip()
      if is_duplicate_character_name(new_name, characters):
        continue
      core_fact = str(item.get("core_fact", "") or "").strip()
      mem = normalize_ai_memory(item)
      mem["updated_act"] = int(act_num)
      mem["updated_story_date"] = resolved_story_date
      if not has_ai_memory_content(mem):
        continue
      new_entry = normalize_character({
          "id": uuid.uuid4().hex[:8],
          "name": new_name,
          "desc": core_fact,
          "active": True,
          "ai_memory": mem,
          "ai_memory_history": [],
      })
      characters.append(new_entry)
      updated_count += 1

  return updated_count, cost_jpy, None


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
これまでの歴史（全幕の要約）と、対象キャラクターが登場した主要幕の生ログをもとに、対象キャラクターの「現在の内面メモリ（ai_memory）」を初回構築してください。

【最重要ルール：バイアス除去とハイブリッド統合】
1. **手動メモの感情記述を鵜呑みにしない**：`reference_manual_note` は従来の人間側メモであり、書き手の願望やバイアスが混じっている可能性がある。種族・陣営・基本性格や客観的事実の参考にはしてよいが、**『真斉への感情・距離感・思惑』は必ず全幕要約と登場幕の生ログにおける実際のやり取りを最優先して、キャラクター本人の視点から再構築すること**。
2. **迎合バイアスの禁止**：安易に「真斉を信頼している」「好意を抱いている」と美化しない。警戒・呆れ・面白がり・利用価値・気まずさ・人外としての余裕や格の違い・無関心など、割り切れない本音をリアルに書くこと。
3. **現在の時点での温度感を重視**：過去の古い距離感のまま止めず、現在（第{current_act}幕時点）における関係性の着地点と今の関心事・企みを中心に据えること。しばらく出番が空いているキャラは「最後に接点があった時の印象と、その後の距離感」として自然に記録すること。
4. **情報の非対称性の厳守**：そのキャラ本人が劇中で実際に体験・見聞・伝聞したことだけを記録し、他者の秘密や別の場所での出来事を混ぜないこと。
5. **形式と文字量**：
   - `impression`：今の真斉に対する率直な印象・距離感（60〜120文字目安）
   - `agenda`：今ひそかに抱えている思惑・関心事・企み（60〜120文字目安）
   - `anchors`：忘れられない出来事・貸し借り・未回収の約束（文字列配列、最大{AI_MEMORY_MAX_ANCHORS}件、各30〜80文字目安。関係の深さに応じて1〜6件程度に自然に収め、無理に枠を埋めない）
   - `updated_story_date`：そのキャラが最後に登場・関与した作中日時（分かれば例：如月七日 16:00、不明なら空文字）

【出力JSONスキーマ（これ以外のキーや説明文は出力しないこと）】
{{
  "id": "対象キャラクターのid",
  "name": "キャラクター名",
  "updated_story_date": "作中日時",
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
    return None, cost_jpy, err

  if (
      "memories" in parsed
      and isinstance(parsed["memories"], list)
      and parsed["memories"]
  ):
    parsed = parsed["memories"][0]

  mem = normalize_ai_memory(parsed)
  mem["updated_act"] = int(current_act)
  if not has_ai_memory_content(mem):
    return None, cost_jpy, "生成結果が空でした"
  return mem, cost_jpy, None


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
            f"**秘めた思惑・関心**\n> {mem['agenda'] or '（なし）'}"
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
  """設定画面最下部のハイブリッド初回生成・検品ツールを描画する（キャラ別登場幕ピンポイント自動参照）"""
  characters = st.session_state.characters
  total_char_count = len(characters)
  mem_filled_cnt = sum(
      1 for c in characters if has_ai_memory_content(c.get("ai_memory"))
  )

  # 直前の一括生成完了通知が残っていればrerun後でも確実に表示する
  last_notice = st.session_state.pop("bootstrap_last_notice", None)
  if last_notice:
    st.success(last_notice)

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

    active_candidates = [
        c
        for c in characters
        if c.get("active", True) and c.get("name", "").strip()
    ]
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
          used_acts_info = {}
          total_cost = 0.0
          errors = []
          for c_obj in selected_objs:
            chosen_acts, c_logs = select_char_act_logs(
                ranked_map.get(c_obj["id"], []),
                act_logs_map,
                boot_acts_per_char,
            )
            mem, c_cost, c_err = bootstrap_single_character_ai_memory(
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
              used_acts_info[c_obj["id"]] = chosen_acts

          if errors and not gen_results:
            st.error(f"⚠️ テスト生成に失敗しました: {' / '.join(errors)}")
          else:
            if errors:
              st.warning(f"⚠️ 一部キャラの生成に失敗: {' / '.join(errors)}")
            st.session_state.bootstrap_preview_results = {
                "results": gen_results,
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
      for cid, mem in prev_data["results"].items():
        c_name = char_lookup.get(cid, {}).get("name", cid)
        ref_acts = used_acts_map.get(cid, [])
        ref_badge = (
            " / ".join([f"第{a}幕" for a in ref_acts])
            if ref_acts
            else "全幕要約のみ（生ログ該当なし）"
        )
        with st.container(border=True):
          st.markdown(f"**{c_name}**　`自動参照生ログ: {ref_badge}`")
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
              if apply_ai_memory_to_character(
                  char_lookup[cid],
                  mem,
                  prev_data["act"],
                  story_date=mem.get("updated_story_date", ""),
              ):
                applied_n += 1
          ok_ap, err_ap = sync_and_save_fn()
          if ok_ap:
            st.session_state.bootstrap_preview_results = None
            st.session_state.bootstrap_last_notice = (
                f"✨ {applied_n}人のAI内面メモリを反映＆保存しました！"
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
          mem, c_cost, c_err = bootstrap_single_character_ai_memory(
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
              if apply_ai_memory_to_character(
                  char_lookup[c_obj["id"]],
                  mem,
                  current_act,
                  story_date=mem.get("updated_story_date", ""),
              ):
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
