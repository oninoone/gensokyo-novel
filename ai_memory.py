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
FACTION_MAX_RUMORS = 5

DEFAULT_FACTIONS_TEMPLATE = [
    {
        "id": "human_village",
        "name": "人間の里（一般の里人・町衆）",
        "scope": "人間の里の住民・町衆・鯢呑亭の客など。里人は『妖怪の飢餓』や『大結界の真実』を一切知らず、純粋に恐怖・畏怖・お祭りの熱狂・商売の賑わい・治安への不安だけで反応する。人里の噂は新聞や酒場・行商経由で外部へも断片的に漏れやすい。",
        "recognition": "未接触・無認知（噂：なし／名前：不知／顔：不明）",
        "sentiment": "真斉の存在はまだ広く知られていない。",
        "rumors": [],
        "active": True,
    },
    {
        "id": "tengu_society",
        "name": "妖怪の山・天狗社会",
        "scope": "妖怪の山の天狗たち（大天狗・鴉天狗・白狼天狗など）。縦社会で上層部・担当記者と一般の哨戒天狗や末端記者では情報に大きなギャップがある。公式報道は事実ベースだが断片的で、真斉の素性や裏の動機までは末端に共有されていない。",
        "recognition": "未接触・無認知（噂：なし／名前：不知／顔：不明）",
        "sentiment": "真斉の存在はまだ組織全体には広まっていない。",
        "rumors": [],
        "active": True,
    },
    {
        "id": "kappa_guild",
        "name": "妖怪の山・河童（技術者組合）",
        "scope": "玄武の沢など妖怪の山の河童たち。実利と技術・商売に敏感で、守矢神社のインフラ案件や山の噂は入ってきやすいが、直接関わった技術者以外には詳しく伝わっておらず他勢力の内情にも疎い。",
        "recognition": "未接触・無認知（噂：なし／名前：不知／顔：不明）",
        "sentiment": "真斉の存在はまだ組合全体には知られていない。",
        "rumors": [],
        "active": True,
    },
    {
        "id": "animal_realm",
        "name": "畜生界・鬼傑組",
        "scope": "畜生界の鬼傑組の組長・幹部・組員たち。地上の情報は組の使いや諜報経由でのみ断片的に届く。畜生界の他組（勁牙組・剛欲同盟など）は鬼傑組の不審な動きをうっすら察知する程度で真斉の存在自体は原則未認知。一般の地上住民も畜生界の内部事情を知らない。",
        "recognition": "未接触・無認知（噂：なし／名前：不知／顔：不明）",
        "sentiment": "鬼傑組全体としてはまだ様子見・未認知。",
        "rumors": [],
        "active": True,
    },
    {
        "id": "former_hell",
        "name": "旧地獄・地底社会",
        "scope": "地霊殿および旧都の鬼・地底妖怪たち。地上とは合意の上で棲み分けており、地上の噂は旧都へ出入りする鬼や使い魔経由で限定的・断片的に伝わる（口づてのため多少尾ひれがつくことはある）。",
        "recognition": "未接触・無認知（噂：なし／名前：不知／顔：不明）",
        "sentiment": "旧都の一般妖怪にはまだ知られていない。",
        "rumors": [],
        "active": True,
    },
    {
        "id": "general_youkai",
        "name": "人里・闘技場周辺の妖怪たち（興行圏の野良妖怪）",
        "scope": "鯢呑亭や特設闘技場の噂が届く範囲にいて、人里の人間への『畏怖の減少（飢餓）』を肌で感じている中堅〜下級の周辺妖怪たち（※霧の湖の妖精や、竹林・魔法の森などの単独行動妖怪とは別枠）。",
        "recognition": "未接触・無認知（噂：なし／名前：不知／顔：不明）",
        "sentiment": "スペルカードルール普及による緩やかな飢餓感の中にいる。",
        "rumors": [],
        "active": True,
    },
    {
        "id": "eientei",
        "name": "永遠亭（迷いの竹林）",
        "scope": "迷いの竹林の永遠亭（月の民・薬師・妖怪兎など）。外部と距離を置く閉鎖的な環境で、他勢力の噂は薬売りの兎が持ち帰る断片程度しか届かない（※主要4名全員と個別メモリが育ったらAI読込OFFで個人枠へ統合可）。",
        "recognition": "未接触・無認知（噂：なし／名前：不知／顔：不明）",
        "sentiment": "真斉の存在はほぼ知られておらず無関心。",
        "rumors": [],
        "active": True,
    },
    {
        "id": "myouren_temple",
        "name": "命蓮寺（妖怪の寺）",
        "scope": "人里近くに建つ妖怪の寺・命蓮寺の僧侶や妖怪たち。人里の信仰や人妖共存の空気に敏感だが、直接接触のない相手の事情までは知らない。",
        "recognition": "未接触・無認知（噂：なし／名前：不知／顔：不明）",
        "sentiment": "真斉とは未接触で存在を認知していない。",
        "rumors": [],
        "active": True,
    },
    {
        "id": "divine_spirit_mausoleum",
        "name": "神霊廟（道教・仙人勢力）",
        "scope": "仙界・神霊廟の道士や仙人たち。人里からの信仰を集める立場にあり、里の空気の変化には関心を持つが、未接触の人物や他勢力の内情までは把握していない。",
        "recognition": "未接触・無認知（噂：なし／名前：不知／顔：不明）",
        "sentiment": "真斉とは未接触で存在を認知していない。",
        "rumors": [],
        "active": True,
    },
]


def normalize_faction_rumors(raw_rumors):
  if not raw_rumors:
    return []
  if isinstance(raw_rumors, str):
    items = [line.strip() for line in raw_rumors.splitlines() if line.strip()]
  elif isinstance(raw_rumors, list):
    items = [str(x).strip() for x in raw_rumors if str(x).strip()]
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
    if len(cleaned) >= FACTION_MAX_RUMORS:
      break
  return cleaned


def normalize_faction(f):
  if not isinstance(f, dict):
    return {
        "id": uuid.uuid4().hex[:8],
        "name": "",
        "scope": "",
        "recognition": "未接触・無認知",
        "sentiment": "",
        "rumors": [],
        "active": True,
        "updated_act": 0,
        "updated_story_date": "",
    }
  try:
    updated_act = int(f.get("updated_act", 0) or 0)
  except (TypeError, ValueError):
    updated_act = 0
  return {
      "id": str(f.get("id") or uuid.uuid4().hex[:8]).strip(),
      "name": str(f.get("name", "") or "").strip(),
      "scope": str(f.get("scope", "") or "").strip(),
      "recognition": str(f.get("recognition", "") or "").strip() or "未接触・無認知",
      "sentiment": str(f.get("sentiment", "") or "").strip(),
      "rumors": normalize_faction_rumors(f.get("rumors")),
      "active": bool(f.get("active", True)),
      "updated_act": updated_act,
      "updated_story_date": str(f.get("updated_story_date", "") or "").strip(),
  }


def make_default_factions():
  return [normalize_faction(dict(item)) for item in DEFAULT_FACTIONS_TEMPLATE]


def normalize_factions_list(raw_factions):
  if not isinstance(raw_factions, list):
    return make_default_factions()
  cleaned = []
  seen_ids = set()
  for f in raw_factions:
    if not isinstance(f, dict):
      continue
    norm = normalize_faction(f)
    if not norm["name"]:
      continue
    if norm["id"] in seen_ids:
      norm["id"] = uuid.uuid4().hex[:8]
    seen_ids.add(norm["id"])
    cleaned.append(norm)
  return cleaned


def apply_faction_update(faction_obj, incoming_dict, act_num, story_date=""):
  """勢力・世論メモリを安全に差分更新する"""
  if not isinstance(incoming_dict, dict):
    return False
  new_rec = str(incoming_dict.get("recognition", "") or "").strip()
  new_sent = str(incoming_dict.get("sentiment", "") or "").strip()
  has_rumors = "rumors" in incoming_dict
  new_rumors = (
      normalize_faction_rumors(incoming_dict.get("rumors"))
      if has_rumors
      else normalize_faction_rumors(faction_obj.get("rumors"))
  )

  curr_rec = str(faction_obj.get("recognition", "") or "").strip()
  curr_sent = str(faction_obj.get("sentiment", "") or "").strip()
  curr_rumors = normalize_faction_rumors(faction_obj.get("rumors"))

  final_rec = new_rec or curr_rec or "未接触・無認知"
  final_sent = new_sent or curr_sent

  if final_rec == curr_rec and final_sent == curr_sent and new_rumors == curr_rumors:
    return False

  faction_obj["recognition"] = final_rec
  faction_obj["sentiment"] = final_sent
  faction_obj["rumors"] = new_rumors
  faction_obj["updated_act"] = int(act_num)
  if story_date:
    faction_obj["updated_story_date"] = str(story_date).strip()
  return True


def build_factions_prompt_block(factions):
  """AIへ送信する『勢力・世論・評判』ブロックを組み立てる（参照範囲を明示）"""
  active_factions = [
      normalize_faction(f)
      for f in (factions or [])
      if f.get("active", True) and str(f.get("name", "") or "").strip()
  ]
  if not active_factions:
    return ""
  lines = [
      "【勢力・世論・評判（原則として当該勢力・現地のみ直接参照可／噂・名前・顔の3段階と上層部・末端の差を厳守／公式報道は断片的事実、口づてのみ多少の尾ひれあり）】"
  ]
  for f in active_factions:
    scope_tag = f"（参照範囲：{f['scope']}）" if f["scope"] else ""
    lines.append(f"・{f['name']}{scope_tag}")
    lines.append(f"  └ 認知度・通り名：{f['recognition']}")
    if f["sentiment"]:
      lines.append(f"  └ 世論・温度感：{f['sentiment']}")
    if f["rumors"]:
      lines.append(f"  └ 飛び交う噂・動き：{' / '.join(f['rumors'])}")
  return "\n".join(lines)


def build_factions_txt_block(factions):
  """AI共有用設定テキスト出力に添える公開・勢力世論ブロック"""
  all_f = [normalize_faction(f) for f in (factions or []) if str(f.get("name", "") or "").strip()]
  if not all_f:
    return ""
  active_f = [f for f in all_f if f.get("active", True)]
  inactive_f = [f for f in all_f if not f.get("active", True)]
  lines = [f"【勢力・世論・評判（AI読込ON：{len(active_f)}勢力）】"]
  if active_f:
    for f in active_f:
      lines.append(f"・{f['name']}（認知度：{f['recognition']}）")
      if f["sentiment"]:
        lines.append(f"  └ 世論・温度感：{f['sentiment']}")
      if f["rumors"]:
        lines.append(f"  └ 飛び交う噂・動き：{' / '.join(f['rumors'])}")
  else:
    lines.append("（なし）")
  if inactive_f:
    lines.append("")
    lines.append(f"【勢力・世論・評判（現在AI読込OFF：{len(inactive_f)}勢力）】")
    for f in inactive_f:
      lines.append(f"・{f['name']}（認知度：{f['recognition']}）")
  return "\n".join(lines)


def bump_factions_widget_rev():
  """AI側で勢力データを書き換えた直後にウィジェットキー世代を進め、古い画面入力による上書きを防ぐ"""
  if hasattr(st, "session_state"):
    st.session_state["factions_widget_rev"] = (
        int(st.session_state.get("factions_widget_rev", 0) or 0) + 1
    )


def sync_factions_from_session_state(factions):
  """設定画面で編集された勢力・世論ウィジェット値をsession_state.factionsへ同期する"""
  rev = int(st.session_state.get("factions_widget_rev", 0) or 0)
  for f in factions or []:
    fid = f["id"]
    k_name = f"fname_{fid}_v{rev}"
    k_act = f"fact_{fid}_v{rev}"
    k_scope = f"fscope_{fid}_v{rev}"
    k_rec = f"frec_{fid}_v{rev}"
    k_sent = f"fsent_{fid}_v{rev}"
    k_rum = f"frum_{fid}_v{rev}"
    if k_name in st.session_state:
      f["name"] = str(st.session_state[k_name] or "").strip() or f["name"]
    if k_act in st.session_state:
      f["active"] = bool(st.session_state[k_act])
    if k_scope in st.session_state:
      f["scope"] = str(st.session_state[k_scope] or "").strip()
    if k_rec in st.session_state:
      f["recognition"] = (
          str(st.session_state[k_rec] or "").strip() or "未接触・無認知"
      )
    if k_sent in st.session_state:
      f["sentiment"] = str(st.session_state[k_sent] or "").strip()
    if k_rum in st.session_state:
      f["rumors"] = normalize_faction_rumors(st.session_state[k_rum])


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
    factions=None,
):
  """幕締め時に裏で (1)登場キャラの内面＆公開事実更新 (2)新規対面キャラの原作準拠枠生成 (3)視界外キャラの裏時間進行 (4)勢力・世論メモリ更新を行う"""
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

  active_factions = [
      f for f in (factions or []) if f.get("active", True) and str(f.get("name", "") or "").strip()
  ]
  faction_by_id = {f["id"]: f for f in active_factions}
  faction_by_name = {f["name"].strip(): f for f in active_factions}
  factions_payload = [
      {
          "id": f["id"],
          "name": f["name"].strip(),
          "scope": sanitize_for_api(f.get("scope", "")).strip(),
          "recognition": sanitize_for_api(f.get("recognition", "")).strip(),
          "sentiment": sanitize_for_api(f.get("sentiment", "")).strip(),
          "rumors": [sanitize_for_api(r) for r in normalize_faction_rumors(f.get("rumors"))],
      }
      for f in active_factions
  ]

  prompt = f"""あなたは東方Project二次創作長編群像劇『真斉幻想禄』の裏方記録官です。
第{act_num}幕のやり取りを踏まえ、以下4点の更新をJSON形式で出力してください。
(1) 登場・関与した既存キャラクターの内面メモリ（`ai_memory`）と公開客観事実メモ（`shared_facts`）の差分更新
(2) この幕で真斉と新たに対面した未登録キャラクターの自動枠作成（原作準拠の性格の芯を含む）
(3) 作中で十分な時間が経過していた場合のみ、真斉の視界の外で進行中の案件を持つ未登場キャラの小さな水面下進捗（`offscreen_updates`）
(4) 勢力・世論・評判（`faction_updates`）の差分更新（実際に認知・世論・噂に変化があった勢力のみ）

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

【勢力・世論・評判の差分更新（faction_updates：情報の説得力と時間経過を厳守）】
9. 今回の幕での出来事（人里への訪問・弾き語り・新聞報道・闘技場の開催・勢力幹部との商談・噂の自然な伝播など）により、認知度・世論・噂に実質的な変化があった勢力だけを `faction_updates` に含めること。変化のない勢力は絶対に更新せず、該当がなければ空配列 `[]` にすること。
   - **認知度の3段階分離（噂・名前・顔）**：`recognition` には必ず「噂／名前／顔」のどこまで知られているかを明記すること（例：`噂：闘技場の裏に紅魔館と繋がる人間がいる／名前：不知／顔：不明（鯢呑亭の常連のみ顔見知り）`）。また天狗や鬼傑組など組織勢力は**上層部と末端の認知ギャップ**も明確に書き分けること。
   - **未接触・無認知の維持**：直接の接点も自然な情報伝播経路（新聞号外・大騒ぎ等）もない未接触勢力に、勝手に真斉の噂を届かせてはいけない。
   - **伝播ルートの塩梅**：『文々。新聞』等の公式報道ルートは**事実ベースだが断片的**（真斉の素性や裏の動機までは伝わらない）とし、過度なデマ捏造は避けること。酒場・行商・口づての噂のみ、多少尾ひれや主観が混じる程度に留めること。
   - **里人の無知の厳守**：人間の里の世論・噂には「妖怪の飢餓」「大結界の真実」など里人が絶対に知らない真意を一切混ぜず、純粋な恐怖・畏怖・熱狂・商売の賑わい・治安への不安だけで記録すること。
   - **噂の鮮度と「日常の慣れ」**：作中で数日〜数週間以上のまとまった時間が経過し新たな興行や騒ぎがなければ、人里や周辺妖怪の熱狂・畏怖が少しずつ冷めて「日常の慣れ」へ向かう推移も自然に反映してよい（※数十分〜数時間しか進んでいない幕では冷まさないこと）。
   - `faction_updates` は設定画面で表に表示されるため、特定個人の秘密や未発表の極秘カード等のネタバレは絶対に混ぜず、その勢力全体の「公の空気・噂・認知」だけを書くこと。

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
  ],
  "faction_updates": [
    {{
      "id": "変化のあった勢力のid",
      "name": "勢力名",
      "recognition": "噂・名前・顔の3段階と上層部/末端差（例：噂：闘技場の裏の人間／名前：不知／顔：不明 など）",
      "sentiment": "世論・温度感・妖怪の飢餓感の推移（50〜110文字目安）",
      "rumors": ["その勢力内で飛び交う噂・表の動き（最大5件、各25〜70文字）"]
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

【現在の勢力・世論・評判（変化があった勢力のみ faction_updates へ出力）】
{json.dumps(factions_payload, ensure_ascii=False, indent=2)}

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

  # 4. 勢力・世論メモリの差分更新
  faction_updates = parsed.get("faction_updates", [])
  factions_changed_any = False
  if isinstance(faction_updates, list) and active_factions:
    for item in faction_updates:
      if not isinstance(item, dict):
        continue
      fid = str(item.get("id", "") or "").strip()
      fname = str(item.get("name", "") or "").strip()
      target_f = faction_by_id.get(fid) or faction_by_name.get(fname)
      if not target_f:
        continue
      if apply_faction_update(
          target_f, item, act_num, story_date=resolved_story_date
      ):
        updated_count += 1
        factions_changed_any = True
  if factions_changed_any:
    bump_factions_widget_rev()

  return updated_count, cost_jpy, None


def bootstrap_factions_from_summaries(
    gemini_client,
    calc_usage_cost_fn,
    factions,
    summaries,
    world_text,
    current_act,
):
  """全幕の要約から、各勢力の現在の認知度・世論・噂（未接触・無認知含む）を一括構築する"""
  target_factions = [
      f for f in (factions or []) if f.get("active", True) and str(f.get("name", "") or "").strip()
  ]
  if not target_factions:
    return {}, "", 0.0, None

  summaries_lines = []
  for idx, s in enumerate(summaries, start=1):
    summaries_lines.append(f"[第{idx}幕]\n{sanitize_for_api(s).strip()}")
  all_summaries_text = (
      "\n---\n".join(summaries_lines)
      if summaries_lines
      else "（要約はまだありません）"
  )
  world_hint = sanitize_for_api(world_text.strip())[:1800] if world_text else ""

  f_specs = [
      {
          "id": f["id"],
          "name": f["name"].strip(),
          "scope": sanitize_for_api(f.get("scope", "")).strip(),
      }
      for f in target_factions
  ]

  prompt = f"""あなたは東方Project二次創作長編群像劇『真斉幻想禄』の世界情勢記録官です。
これまでの全幕の要約（第1〜{max(1, len(summaries))}幕）をもとに、指定された各勢力における「現在（第{current_act}幕時点）の真斉・闘技場に対する認知度・世論・飛び交う噂」をリアリティ重視で初回構築してください。

【最重要ルール：情報の非対称性と説得力の厳守】
1. **未接触・無認知を大切に守る**：
   - 劇中でまだ直接接触しておらず、大々的な接点もない勢力（命蓮寺、神霊廟、門前で一度すれ違っただけの永遠亭など）に対して、無理に真斉の評判や詳しい噂を捏造しないこと。
   - 本当に接点がない勢力は、素直に `recognition` を `未接触・無認知（噂：なし／名前：不知／顔：不明）`（あるいは『噂：闘技場の噂が薄く届いた程度／名前：不知／顔：不明』）とし、過度な認知を絶対に与えないこと。
2. **認知度の3段階分離（噂・名前・顔）と「上層部と末端・他派閥のギャップ」**：
   - すべての勢力の `recognition` で「噂／名前／顔」のどこまで割れているかを明記すること（例：人間の里なら『噂：紅魔館の背後にいる謎の興行師／名前：不知／顔：不明（鯢呑亭の常連の一部だけ顔見知り）』）。
   - 天狗社会は「上層部（龍や文など担当記者）は名前・顔・理念まで把握しているが、一般の哨戒天狗や末端記者は断片的な噂程度」、河童は「にとり等関わった一部以外は無関心」、鬼傑組は「組長・美天など幹部筋は注目しているが、畜生界の他組は真斉を未認知」といった**組織内部の格差**を正確に描くこと。
3. **伝播ルートの塩梅と「人間の里の無知」の厳守**：
   - 『文々。新聞』等の公式報道は**事実ベースだが断片的**とし、コントのような過度なデマ捏造は避けること（酒場・行商の口づての噂のみ多少尾ひれがつく程度）。
   - **人間の里の世論・噂には「妖怪の飢餓」「大結界の真実」など里人が知り得ない前提を一切混ぜないこと**。里人は純粋に恐怖・畏怖・お祭りの熱狂・商売の賑わい・治安への不安だけで反応する。
4. **ネタバレ・未発表情報・個人秘密の混入禁止**：
   - 特定個人だけが知っている秘密（菫子の外の世界の秘密、こいしの無意識の錨、さとりの読心など）や、公式未発表の次期対戦カード（天子 vs 紫など）は絶対に勢力メモリへ混ぜないこと。
5. **文字量と形式**：
   - `recognition`：噂・名前・顔の3段階と上層部/末端差（25〜80文字目安。未接触なら「未接触・無認知」を明記）
   - `sentiment`：現在の世論・空気感・（周辺妖怪など妖怪勢力なら）飢餓感の推移（50〜110文字目安）
   - `rumors`：その勢力内で飛び交う具体的な噂や表の動き（文字列の配列、0〜5件、各25〜70文字目安。未接触・無認知なら0〜1件で可）

【出力JSONスキーマ（これ以外のキーや説明文は出力しないこと）】
{{
  "latest_story_date": "最新幕時点の作中日時（分かれば例：如月八日 09:00、不明なら空文字）",
  "factions": [
    {{
      "id": "対象勢力のid",
      "name": "勢力名",
      "recognition": "...",
      "sentiment": "...",
      "rumors": ["...", "..."]
    }}
  ]
}}

【世界観の前提】
{world_hint}

【構築対象の勢力一覧】
{json.dumps(f_specs, ensure_ascii=False, indent=2)}

【これまでの歴史（全幕の要約）】
{all_summaries_text}
"""

  parsed, cost_jpy, err = call_helium_json(
      gemini_client, calc_usage_cost_fn, prompt, thinking_level="medium"
  )
  if err or not parsed:
    return {}, "", cost_jpy, err

  latest_date = str(parsed.get("latest_story_date", "") or "").strip()
  items = parsed.get("factions", [])
  if not isinstance(items, list):
    return {}, latest_date, cost_jpy, "factions配列が見つかりませんでした"

  by_id = {f["id"]: f for f in target_factions}
  by_name = {f["name"].strip(): f for f in target_factions}
  results = {}
  for item in items:
    if not isinstance(item, dict):
      continue
    fid = str(item.get("id", "") or "").strip()
    fname = str(item.get("name", "") or "").strip()
    matched = by_id.get(fid) or by_name.get(fname)
    if matched:
      results[matched["id"]] = item

  return results, latest_date, cost_jpy, None


def render_factions_section(sync_and_save_fn):
  """設定画面の『勢力・世論・評判』セクション（公開・編集可能・新規勢力追加可）を描画する"""
  factions = st.session_state.get("factions", [])
  active_cnt = sum(1 for f in factions if f.get("active", True))
  total_cnt = len(factions)

  st.subheader(
      f"🏘️ 勢力・世論・評判（読込中: {active_cnt}/{total_cnt}勢力）"
  )
  st.caption(
      "💡 人里や各勢力からの認知度・世論・噂です（表の評判なので常時閲覧・手動編集OK／幕締めでも自動更新されます）。"
      "プロンプト側で『当該勢力・現地のみ直接参照可（噂・名前・顔の3段階＋上層部/末端差を厳守）、公式報道は断片的事実・口づてのみ多少の尾ひれ』と厳格に制御しています。"
  )

  with st.expander("➕ 新しい勢力を追加する", expanded=False):
    with st.form("add_faction_form", clear_on_submit=True):
      new_f_name = st.text_input(
          "勢力名",
          placeholder="例：香霖堂・魔法の森の周辺 / 輝針城勢力 など",
      )
      new_f_scope = st.text_input(
          "参照範囲・情報の伝播ルール",
          placeholder="例：魔法の森周辺の住人や道具屋。人里からの噂は行商や魔理沙経由で断片的に届く。",
      )
      new_f_rec = st.text_input(
          "初期の認知度・通り名",
          value="未接触・無認知（噂：なし／名前：不知／顔：不明）",
      )
      new_f_sent = st.text_area(
          "初期の世論・温度感",
          value="真斉とは未接触で存在を認知していない。",
          height=75,
      )
      if st.form_submit_button("勢力リストに追加", use_container_width=True):
        if new_f_name.strip():
          new_fid = uuid.uuid4().hex[:8]
          st.session_state.factions.append(
              normalize_faction({
                  "id": new_fid,
                  "name": new_f_name.strip(),
                  "scope": new_f_scope.strip(),
                  "recognition": new_f_rec.strip() or "未接触・無認知",
                  "sentiment": new_f_sent.strip(),
                  "rumors": [],
                  "active": True,
              })
          )
          ok_add, err_add = sync_and_save_fn()
          if ok_add:
            st.toast(f"✨ 勢力『{new_f_name.strip()}』を追加＆保存しました！")
            st.rerun()
          else:
            st.error(f"⚠️ 追加の保存に失敗しました: {err_add}")

  f_rev = int(st.session_state.get("factions_widget_rev", 0) or 0)
  for idx, fac in enumerate(factions):
    fid = fac["id"]
    rec_short = str(fac.get("recognition", "") or "未接触・無認知").strip()
    if len(rec_short) > 26:
      rec_short = rec_short[:26] + "…"
    rumors_list = normalize_faction_rumors(fac.get("rumors"))
    act_tag = f" / 第{fac.get('updated_act', 0)}幕更新" if fac.get("updated_act", 0) > 0 else ""
    status_icon = "🟢" if fac.get("active", True) else "⚪"

    with st.expander(
        f"{status_icon} {fac['name']} — 【{rec_short}】（噂{len(rumors_list)}件{act_tag}）",
        expanded=False,
    ):
      f_col1, f_col2 = st.columns([4, 1])
      with f_col1:
        upd_fname = st.text_input(
            "勢力名",
            value=fac["name"],
            key=f"fname_{fid}_v{f_rev}",
        )
      with f_col2:
        upd_fact = st.checkbox(
            "AI読込",
            value=fac.get("active", True),
            key=f"fact_{fid}_v{f_rev}",
        )
      upd_scope = st.text_input(
          "参照範囲・情報の伝播ルール（どのキャラが知り得るか）",
          value=fac.get("scope", ""),
          key=f"fscope_{fid}_v{f_rev}",
      )
      upd_rec = st.text_input(
          "認知度・通り名",
          value=fac.get("recognition", "未接触・無認知"),
          key=f"frec_{fid}_v{f_rev}",
      )
      upd_sent = st.text_area(
          "世論・温度感・飢餓感の推移",
          value=fac.get("sentiment", ""),
          height=85,
          key=f"fsent_{fid}_v{f_rev}",
      )
      rumors_text_val = "\n".join(rumors_list)
      rumors_h = max(85, min(200, (len(rumors_list) + 2) * 28))
      upd_rumors_txt = st.text_area(
          f"飛び交う噂・表の動き（1行1件・最大{FACTION_MAX_RUMORS}件）",
          value=rumors_text_val,
          height=rumors_h,
          key=f"frum_{fid}_v{f_rev}",
          placeholder="未接触・無認知なら空欄のままでOKです（幕締めで自動更新されます）",
      )

      factions[idx]["name"] = upd_fname.strip() or fac["name"]
      factions[idx]["active"] = upd_fact
      factions[idx]["scope"] = upd_scope.strip()
      factions[idx]["recognition"] = upd_rec.strip() or "未接触・無認知"
      factions[idx]["sentiment"] = upd_sent.strip()
      factions[idx]["rumors"] = normalize_faction_rumors(upd_rumors_txt)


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
  # 0. 勢力・世論・評判メモリ 一括初回構築ツール（全幕要約から自動反映）
  # ------------------------------------------------------------------
  factions_list = st.session_state.get("factions", [])
  active_factions_list = [
      f for f in factions_list if f.get("active", True) and str(f.get("name", "") or "").strip()
  ]
  factions_inited_cnt = sum(
      1 for f in factions_list if int(f.get("updated_act", 0) or 0) > 0
  )
  with st.expander(
      f"🌍 勢力・世論・評判 一括初回構築（全幕要約から反映 / 構築済み: {factions_inited_cnt}/{len(factions_list)}勢力）",
      expanded=False,
  ):
    st.caption(
        "これまでの全幕要約から、人里・天狗・河童・鬼傑組・旧地獄・興行圏の周辺妖怪・永遠亭・命蓮寺・神霊廟など"
        "各勢力の『現在の認知度・世論・噂』を1回のAPI呼び出しで一括構築します（目安約10〜18円）。"
        "未接触勢力は『未接触・無認知』のまま維持され、既存のキャラ内面メモリや公開約束メモには一切触れません。"
    )
    if st.button(
        f"🌍 有効な {len(active_factions_list)} 勢力の世論・評判を全幕要約から一括構築＆保存",
        key="btn_bootstrap_factions_all",
        type="primary",
        disabled=(len(active_factions_list) == 0),
        use_container_width=True,
    ):
      with st.spinner("全幕の要約から幻想郷の各勢力の世論・評判を構築中..."):
        f_res_map, f_date, f_cost, f_err = bootstrap_factions_from_summaries(
            gemini_client,
            calc_usage_cost_fn,
            active_factions_list,
            st.session_state.summaries,
            st.session_state.world_text,
            current_act,
        )
        if f_err:
          st.error(f"⚠️ 勢力・世論の構築に失敗しました: {f_err}")
        else:
          f_lookup = {f["id"]: f for f in factions_list}
          upd_f_cnt = 0
          for fid, item in f_res_map.items():
            if fid in f_lookup:
              apply_faction_update(
                  f_lookup[fid], item, current_act, story_date=f_date
              )
              # 変化なし（未接触のまま）の勢力も構築済みマーク（updated_act）を付ける
              f_lookup[fid]["updated_act"] = int(current_act)
              if f_date:
                f_lookup[fid]["updated_story_date"] = f_date
              upd_f_cnt += 1
          # ウィジェット世代を進めて、上部の旧入力欄の値で上書きされるのを完全に防ぐ
          bump_factions_widget_rev()
          ok_fs, err_fs = sync_and_save_fn()
          if ok_fs:
            st.session_state.bootstrap_last_notice = (
                f"🌍 {upd_f_cnt}勢力の世論・評判を一括構築＆保存しました（目安コスト: 約 {f_cost:.2f} 円）"
            )
            st.rerun()
          else:
            st.error(f"⚠️ 構築は完了しましたがDB保存に失敗しました: {err_fs}")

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
