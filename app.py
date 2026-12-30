import html
import json
import re
import time
import uuid
from google import genai
from google.genai import types
import streamlit as st
import streamlit.components.v1 as components
from supabase import create_client
from ai_memory import (
    build_factions_prompt_block,
    build_factions_txt_block,
    has_ai_memory_content,
    make_default_factions,
    normalize_ai_memory,
    normalize_character,
    normalize_factions_list,
    normalize_shared_facts,
    render_bootstrap_tool,
    render_character_ai_memory_box,
    render_factions_section,
    sync_factions_from_session_state,
    update_characters_ai_memory_for_act,
)
from story_prompts import (
    CUSTOM_SAFETY_SETTINGS,
    SYSTEM_INSTRUCTION,
    is_refusal_response,
    roll_secret_encounter_directive,
    sanitize_for_api,
)

try:
  from openai import OpenAI
except ImportError:
  OpenAI = None


# 1. 接続初期化（@st.cache_resourceで接続を使い回し、暗黙キャッシュのヒット率を最大化）
@st.cache_resource
def get_gemini_client():
  return genai.Client(api_key=st.secrets["GEMINI_API_KEY"])


@st.cache_resource
def get_meta_client():
  if OpenAI is None:
    return None
  api_key = str(st.secrets.get("META_API_KEY", "")).strip()
  if not api_key:
    return None
  return OpenAI(api_key=api_key, base_url="https://api.meta.ai/v1")


@st.cache_resource
def get_openai_client():
  if OpenAI is None:
    return None
  api_key = str(st.secrets.get("OPENAI_API_KEY", "")).strip()
  if not api_key:
    return None
  return OpenAI(api_key=api_key)


@st.cache_resource
def get_supabase_client():
  return create_client(
      st.secrets["SUPABASE_URL"], st.secrets["SUPABASE_KEY"]
  )


gemini_client = get_gemini_client()

SAVE_ID = "main_story"
ACT_ROW_PREFIX = "act_"
STORAGE_VERSION_SPLIT = 2
WINDOW_ROUNDS = 10  # 10往復（20メッセージ）を一幕として管理
USD_JPY = 158.58  # 現在の為替レート
EMPTY_ACTION_PLACEHOLDER = "（そのまま現在の状況や行為をさらに一歩進める）"


def is_meta_model(model_name):
  return str(model_name).startswith("muse-")


def is_openai_model(model_name):
  return str(model_name).startswith("gpt-")


def is_helium_model(model_name):
  return "helium" in str(model_name).lower()


def map_thinking_to_effort(thinking_limit):
  """既存の思考トークン上限スライダーを Muse Spark 1.3 の reasoning_effort へ変換する"""
  mapping = {
      0: "minimal",
      256: "low",
      1024: "medium",
      2048: "high",
      3072: "xhigh",
  }
  return mapping.get(thinking_limit, "high")


def map_thinking_to_helium_level(thinking_limit):
  """思考トークン上限スライダーを Gemini Helium の thinking_level（5段階）へ変換する"""
  mapping = {
      0: "minimal",
      256: "low",
      1024: "medium",
      2048: "high",
      3072: "xhigh",
  }
  return mapping.get(thinking_limit, "high")


def map_thinking_to_openai_effort(thinking_limit):
  """思考トークン上限スライダーを OpenAI GPT-6 系（Astra / Sol）の reasoning_effort へ変換する"""
  # GPT-6.3 Astra / GPT-6.2 Sol は none / minimal 非対応（HTTP 400）のため最小を low にする
  mapping = {
      0: "low",
      256: "low",
      1024: "medium",
      2048: "high",
      3072: "xhigh",
  }
  return mapping.get(thinking_limit, "medium")


def _get_field(obj, key, default=0):
  if obj is None:
    return default
  if isinstance(obj, dict):
    val = obj.get(key, default)
  else:
    val = getattr(obj, key, default)
  return default if val is None else val


def clear_prepared_exports():
  """物語更新・巻き戻し・リセット時に古い出力キャッシュを破棄する"""
  st.session_state.prepared_backup_json = None
  st.session_state.prepared_all_logs_txt = None
  st.session_state.prepared_recent_txt = None
  st.session_state.prepared_act_range_txt = None



# ★直近ログをGemini API本来のマルチターン配列（user / model）に整える関数
def build_multiturn_contents(
    recent_messages, sanitized_action, secret_directive=""
):
  contents = []
  for m in recent_messages:
    api_role = "user" if m.get("role") == "user" else "model"
    text = sanitize_for_api(m.get("content", "")).strip()
    if not text:
      text = EMPTY_ACTION_PLACEHOLDER if api_role == "user" else "……"

    if not contents and api_role != "user":
      continue

    if contents and contents[-1].role == api_role:
      prev_text = contents[-1].parts[0].text
      contents[-1] = types.Content(
          role=api_role,
          parts=[types.Part.from_text(text=f"{prev_text}\n\n{text}")],
      )
    else:
      contents.append(
          types.Content(
              role=api_role,
              parts=[types.Part.from_text(text=text)],
          )
      )

  latest_user_text = sanitized_action.strip() or EMPTY_ACTION_PLACEHOLDER
  if secret_directive:
    latest_user_text = f"{latest_user_text}{secret_directive}"

  if contents and contents[-1].role == "user":
    prev_text = contents[-1].parts[0].text
    contents[-1] = types.Content(
        role="user",
        parts=[types.Part.from_text(text=f"{prev_text}\n\n{latest_user_text}")],
    )
  else:
    contents.append(
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=latest_user_text)],
        )
    )
  return contents


# ★直近ログをOpenAI互換（OpenAI / Meta）のメッセージ配列へ変換するアダプター関数
def build_openai_messages(
    system_instruction_text,
    recent_messages,
    sanitized_action,
    secret_directive="",
):
  conv = []
  for m in recent_messages:
    api_role = "user" if m.get("role") == "user" else "assistant"
    text = sanitize_for_api(m.get("content", "")).strip()
    if not text:
      text = EMPTY_ACTION_PLACEHOLDER if api_role == "user" else "……"

    if not conv and api_role != "user":
      continue

    if conv and conv[-1]["role"] == api_role:
      conv[-1]["content"] = f"{conv[-1]['content']}\n\n{text}"
    else:
      conv.append({"role": api_role, "content": text})

  latest_user_text = sanitized_action.strip() or EMPTY_ACTION_PLACEHOLDER
  if secret_directive:
    latest_user_text = f"{latest_user_text}{secret_directive}"

  if conv and conv[-1]["role"] == "user":
    conv[-1]["content"] = f"{conv[-1]['content']}\n\n{latest_user_text}"
  else:
    conv.append({"role": "user", "content": latest_user_text})

  messages = [{"role": "developer", "content": system_instruction_text}] + conv
  conv_chars = sum(len(m["content"]) for m in conv)
  return messages, conv_chars


# ★usage_metadata の生データを診断用に整形する関数
def format_usage_raw(usage_meta):
  if not usage_meta:
    return "usage_metadata: None"
  try:
    if hasattr(usage_meta, "model_dump"):
      return json.dumps(
          usage_meta.model_dump(exclude_none=False),
          ensure_ascii=False,
          indent=2,
          default=str,
      )
    return str(usage_meta)
  except Exception:
    return str(usage_meta)


# ★Gemini用: usage_metadataから隠れ思考トークンを含めて正確に料金を計算する関数
def calc_usage_cost(usage_meta, model_name="models/gemini-4-argon"):
  if not usage_meta:
    return 0.0, 0, 0, 0, 0
  in_tok = getattr(usage_meta, "prompt_token_count", 0) or 0
  cache_tok = getattr(usage_meta, "cached_content_token_count", 0) or 0
  out_tok = getattr(usage_meta, "candidates_token_count", 0) or 0
  total_tok = getattr(usage_meta, "total_token_count", 0) or 0
  th_tok = getattr(usage_meta, "thoughts_token_count", 0) or 0

  if th_tok == 0 and total_tok > (in_tok + out_tok):
    th_tok = total_tok - in_tok - out_tok

  un_in_tok = max(0, in_tok - cache_tok)

  if is_helium_model(model_name):
    in_rate = 1.50
    cache_rate = 0.075  # Helium暗黙キャッシュ読込（95%OFF）
    out_rate = 7.50
  elif "4-neon" in model_name:
    in_rate = 3.00
    cache_rate = 0.15
    out_rate = 15.00
  else:
    in_rate = 4.00
    cache_rate = 0.20
    out_rate = 20.00

  usd = (
      (un_in_tok * in_rate / 1_000_000)
      + (cache_tok * cache_rate / 1_000_000)
      + ((out_tok + th_tok) * out_rate / 1_000_000)
  )
  return usd * USD_JPY, un_in_tok, cache_tok, th_tok, out_tok


# ★Meta用: OpenAI互換usageから料金を計算する関数（completion_tokens内のreasoning重複を防止）
def calc_meta_usage_cost(usage_meta, model_name="muse-spark-1.3"):
  if not usage_meta:
    return 0.0, 0, 0, 0, 0

  in_tok = _get_field(usage_meta, "prompt_tokens", 0)
  comp_tok = _get_field(usage_meta, "completion_tokens", 0)

  prompt_details = _get_field(usage_meta, "prompt_tokens_details", None)
  cache_tok = _get_field(prompt_details, "cached_tokens", 0)

  comp_details = _get_field(usage_meta, "completion_tokens_details", None)
  th_tok = _get_field(comp_details, "reasoning_tokens", 0)

  un_in_tok = max(0, in_tok - cache_tok)
  out_tok = max(0, comp_tok - th_tok)

  # muse-spark-1.3 (Standard) の100万トークンあたり単価（USD）
  in_rate = 1.25
  cache_rate = 0.15
  out_rate = 4.25

  usd = (
      (un_in_tok * in_rate / 1_000_000)
      + (cache_tok * cache_rate / 1_000_000)
      + (comp_tok * out_rate / 1_000_000)
  )
  return usd * USD_JPY, un_in_tok, cache_tok, th_tok, out_tok


# ★OpenAI用: GPT-6.3 Astra / GPT-6.2 Sol の料金を計算する関数（長文レート＆キャッシュ書込対応）
def calc_openai_usage_cost(usage_meta, model_name="gpt-6.3-astra"):
  if not usage_meta:
    return 0.0, 0, 0, 0, 0

  in_tok = _get_field(usage_meta, "prompt_tokens", 0)
  comp_tok = _get_field(usage_meta, "completion_tokens", 0)

  prompt_details = _get_field(usage_meta, "prompt_tokens_details", None)
  cache_tok = _get_field(prompt_details, "cached_tokens", 0)
  cache_write_tok = (
      _get_field(prompt_details, "cache_creation_tokens", 0)
      or _get_field(prompt_details, "cache_write_tokens", 0)
      or 0
  )

  comp_details = _get_field(usage_meta, "completion_tokens_details", None)
  th_tok = _get_field(comp_details, "reasoning_tokens", 0)

  un_in_tok = max(0, in_tok - cache_tok)
  plain_in_tok = max(0, un_in_tok - cache_write_tok)
  out_tok = max(0, comp_tok - th_tok)

  # 272,000入力トークン超は長文レート適用
  is_long_ctx = in_tok > 272_000
  if "6.2-sol" in model_name:
    in_rate = 4.00 if is_long_ctx else 2.00
    cache_write_rate = 5.00 if is_long_ctx else 2.50
    cache_rate = 0.20 if is_long_ctx else 0.10
    out_rate = 15.00 if is_long_ctx else 10.00
  else:  # gpt-6.3-astra
    in_rate = 16.00 if is_long_ctx else 8.00
    cache_write_rate = 20.00 if is_long_ctx else 10.00
    cache_rate = 0.80 if is_long_ctx else 0.40
    out_rate = 60.00 if is_long_ctx else 40.00

  usd = (
      (plain_in_tok * in_rate / 1_000_000)
      + (cache_write_tok * cache_write_rate / 1_000_000)
      + (cache_tok * cache_rate / 1_000_000)
      + (comp_tok * out_rate / 1_000_000)
  )
  return usd * USD_JPY, un_in_tok, cache_tok, th_tok, out_tok


# ★画面スクロール制御用ヘルパー
def execute_scroll(direction="top"):
  nonce = time.time()
  anchor_id = "page-top-anchor" if direction == "top" else "page-bottom-anchor"
  block_pos = "start" if direction == "top" else "end"
  target_y = "0" if direction == "top" else "el.scrollHeight"
  win_y = "0" if direction == "top" else "doc.body.scrollHeight"

  js_code = f"""
    <script>
    // scroll trigger: {nonce}
    const doScroll = () => {{
        const doc = window.parent.document;
        const anchor = doc.getElementById('{anchor_id}');
        if (anchor) {{
            anchor.scrollIntoView({{ behavior: 'smooth', block: '{block_pos}' }});
        }}
        doc.querySelectorAll('*').forEach(el => {{
            if (el.closest('[data-testid="stSidebar"]')) return;
            if (el.scrollHeight > el.clientHeight + 10) {{
                const style = window.parent.getComputedStyle(el);
                if (style.overflowY === 'auto' || style.overflowY === 'scroll' || el.tagName === 'HTML' || el.tagName === 'BODY') {{
                    el.scrollTo({{ top: {target_y}, behavior: 'smooth' }});
                }}
            }}
        }});
        window.parent.scrollTo({{ top: {win_y}, behavior: 'smooth' }});
    }};
    setTimeout(doScroll, 80);
    setTimeout(doScroll, 320);
    </script>
    """
  components.html(js_code, height=0)


# ==============================================================================
# 2. DB操作（幕ごと分割ストレージ ＋ レガシー自動互換 ＋ 安全お引っ越し）
# ==============================================================================
def get_act_row_id(act_num):
  return f"{ACT_ROW_PREFIX}{int(act_num):04d}"


def strip_null_chars(obj):
  """PostgreSQL JSONBが拒否するヌル文字（\\x00）を再帰的に除去する"""
  if isinstance(obj, str):
    return obj.replace("\x00", "")
  if isinstance(obj, list):
    return [strip_null_chars(x) for x in obj]
  if isinstance(obj, dict):
    return {k: strip_null_chars(v) for k, v in obj.items()}
  return obj


def get_json_kb(obj):
  try:
    return len(json.dumps(obj, ensure_ascii=False).encode("utf-8")) / 1024.0
  except Exception:
    return 0.0


def format_supabase_error(e):
  parts = [f"種別: {type(e).__name__}"]
  for attr in ("code", "message", "details", "hint"):
    val = getattr(e, attr, None)
    if val:
      parts.append(f"{attr}: {val}")
  if len(parts) == 1:
    parts.append(str(e))
  return " / ".join(parts)


def make_meta_entry():
  return {
      "role": "system_meta",
      "content": json.dumps(
          {"storage_version": STORAGE_VERSION_SPLIT}, ensure_ascii=False
      ),
      "act": -2,
  }


def detect_storage_mode(main_messages):
  """main_story の中身から分割モードかレガシーモードかを判定する"""
  has_v2_meta = False
  has_act_msgs = False
  for m in main_messages:
    if m.get("act") == -2 and m.get("role") == "system_meta":
      try:
        meta = json.loads(m.get("content", "{}"))
        if meta.get("storage_version", 1) >= STORAGE_VERSION_SPLIT:
          has_v2_meta = True
      except Exception:
        pass
    elif m.get("act", 1) >= 1:
      has_act_msgs = True
  if has_v2_meta and not has_act_msgs:
    return "split"
  return "legacy"


def fetch_main_row():
  last_err = None
  for attempt in range(3):
    try:
      if attempt > 0:
        get_supabase_client.clear()
      client = get_supabase_client()
      res = (
          client.table("novel_saves")
          .select("*")
          .eq("id", SAVE_ID)
          .single()
          .execute()
      )
      if res.data:
        return res.data.get("summaries", []), res.data.get("messages", []), None
      return [], [], None
    except Exception as e:
      last_err = format_supabase_error(e)
      if attempt < 2:
        time.sleep(1.0 * (attempt + 1))
  return [], [], last_err


def fetch_acts_batch(act_nums):
  """指定した幕番号の生ログを1回のクエリでまとめて取得する"""
  valid_acts = sorted({int(a) for a in act_nums if int(a) >= 1})
  if not valid_acts:
    return {}, None
  row_ids = [get_act_row_id(a) for a in valid_acts]
  last_err = None
  for attempt in range(3):
    try:
      if attempt > 0:
        get_supabase_client.clear()
      client = get_supabase_client()
      res = (
          client.table("novel_saves")
          .select("id, messages")
          .in_("id", row_ids)
          .execute()
      )
      result = {a: [] for a in valid_acts}
      for row in res.data or []:
        rid = row.get("id", "")
        if rid.startswith(ACT_ROW_PREFIX):
          try:
            a_num = int(rid[len(ACT_ROW_PREFIX) :])
            result[a_num] = row.get("messages", []) or []
          except ValueError:
            pass
      return result, None
    except Exception as e:
      last_err = format_supabase_error(e)
      if attempt < 2:
        time.sleep(1.0 * (attempt + 1))
  return {}, last_err


def save_act_row(act_num, act_messages):
  """指定した1幕の生ログだけを軽量保存（約20〜35KB）"""
  if st.session_state.get("db_load_failed", False):
    err_msg = "初回DB読込に失敗しているため、既存データ保護のため保存を停止しました。"
    st.session_state.unsaved_error = err_msg
    return False, err_msg

  clean_msgs = strip_null_chars(act_messages)
  row_id = get_act_row_id(act_num)
  payload = {"id": row_id, "summaries": [], "messages": clean_msgs}
  payload_kb = get_json_kb(payload)
  st.session_state.last_save_kb = payload_kb
  st.session_state.last_save_label = f"第 {act_num} 幕レコード単体"

  last_err = None
  for attempt in range(3):
    try:
      if attempt > 0:
        get_supabase_client.clear()
      client = get_supabase_client()
      client.table("novel_saves").upsert(payload, on_conflict="id").execute()
      st.session_state.unsaved_error = None
      st.session_state.pending_retry = None
      return True, None
    except Exception as e:
      last_err = (
          f"{format_supabase_error(e)} （{row_id} 送信量: 約 {payload_kb:.1f} KB）"
      )
      if attempt < 2:
        time.sleep(1.5 * (attempt + 1))

  st.session_state.unsaved_error = last_err
  st.session_state.pending_retry = {"type": "act", "act": act_num}
  return False, last_err


def build_memo_entry(world_text, characters, factions=None):
  clean_chars = []
  for c in characters:
    norm = normalize_character(c)
    if norm["name"]:
      clean_chars.append(norm)
  if factions is None:
    raw_factions = st.session_state.get("factions", [])
  else:
    raw_factions = factions
  clean_factions = normalize_factions_list(raw_factions) if raw_factions else []
  if world_text.strip() or clean_chars or clean_factions:
    payload = json.dumps(
        {
            "world": world_text.strip(),
            "characters": clean_chars,
            "factions": clean_factions,
        },
        ensure_ascii=False,
    )
    return {"role": "memo", "content": payload, "act": -1}
  return None


def save_main_row(
    summaries, world_text, characters, allow_empty=False, factions=None
):
  """親レコード（main_story：要約＋設定メモのみ）を保存"""
  if st.session_state.get("db_load_failed", False) and not allow_empty:
    err_msg = "初回DB読込に失敗しているため、既存データ保護のため保存を停止しました。"
    st.session_state.unsaved_error = err_msg
    return False, err_msg

  clean_summaries = strip_null_chars(summaries)
  if st.session_state.storage_mode == "split":
    main_msgs = []
    memo_entry = build_memo_entry(world_text, characters, factions=factions)
    if memo_entry:
      main_msgs.append(memo_entry)
    main_msgs.append(make_meta_entry())
  else:
    main_msgs = save_structured_memo(
        st.session_state.legacy_messages,
        world_text,
        characters,
        factions=factions,
    )
    st.session_state.legacy_messages = main_msgs

  clean_msgs = strip_null_chars(main_msgs)
  payload = {"summaries": clean_summaries, "messages": clean_msgs}
  payload_kb = get_json_kb(payload)
  st.session_state.last_save_kb = payload_kb
  st.session_state.last_save_label = (
      "親レコード（要約＋設定）"
      if st.session_state.storage_mode == "split"
      else "全データ一括（移行前）"
  )

  last_err = None
  for attempt in range(3):
    try:
      if attempt > 0:
        get_supabase_client.clear()
      client = get_supabase_client()
      client.table("novel_saves").update(payload).eq("id", SAVE_ID).execute()
      st.session_state.unsaved_error = None
      st.session_state.pending_retry = None
      return True, None
    except Exception as e:
      last_err = (
          f"{format_supabase_error(e)} （main_story 送信量: 約 {payload_kb:.1f} KB）"
      )
      if attempt < 2:
        time.sleep(1.5 * (attempt + 1))

  st.session_state.unsaved_error = last_err
  st.session_state.pending_retry = {"type": "main"}
  return False, last_err


def migrate_to_split_storage():
  """レガシー1行データを幕ごと行へ安全に2段階移行する（失敗時は元データ無傷）"""
  summaries = st.session_state.summaries
  all_msgs = st.session_state.legacy_messages
  fallback_act = len(summaries) + 1

  grouped = {}
  for m in all_msgs:
    act = m.get("act")
    if act is None:
      act = fallback_act
    if act >= 1:
      entry = dict(m)
      entry["act"] = act
      grouped.setdefault(act, []).append(entry)

  act_nums = sorted(grouped.keys())
  progress_bar = st.progress(0.0, text="幕ごとのデータを移行準備中...")

  batch_size = 10
  total_acts = max(1, len(act_nums))
  written_ids = []

  for start_idx in range(0, len(act_nums), batch_size):
    batch_nums = act_nums[start_idx : start_idx + batch_size]
    rows = []
    for a_num in batch_nums:
      rid = get_act_row_id(a_num)
      rows.append({
          "id": rid,
          "summaries": [],
          "messages": strip_null_chars(grouped[a_num]),
      })
      written_ids.append(rid)

    ok_batch = False
    last_err = None
    for attempt in range(3):
      try:
        if attempt > 0:
          get_supabase_client.clear()
        client = get_supabase_client()
        client.table("novel_saves").upsert(rows, on_conflict="id").execute()
        ok_batch = True
        break
      except Exception as e:
        last_err = format_supabase_error(e)
        if attempt < 2:
          time.sleep(1.5 * (attempt + 1))

    if not ok_batch:
      progress_bar.empty()
      return (
          False,
          f"第 {batch_nums[0]}〜{batch_nums[-1]} 幕の書き込みで失敗しました（元の main_story は無傷です）: {last_err}",
      )

    done_ratio = min(1.0, (start_idx + len(batch_nums)) / total_acts * 0.85)
    progress_bar.progress(
        done_ratio,
        text=f"幕レコード保存中... ({start_idx + len(batch_nums)} / {len(act_nums)} 幕完了)",
    )

  if written_ids:
    try:
      client = get_supabase_client()
      verify_ids = []
      for i in range(0, len(written_ids), 50):
        chunk = written_ids[i : i + 50]
        res = (
            client.table("novel_saves")
            .select("id")
            .in_("id", chunk)
            .execute()
        )
        verify_ids.extend([r["id"] for r in (res.data or [])])
      if len(set(verify_ids)) < len(set(written_ids)):
        progress_bar.empty()
        return (
            False,
            f"検証エラー: 書き込み予定 {len(set(written_ids))} 幕に対し、確認できたのは {len(set(verify_ids))} 幕でした（元の main_story は無傷です）。",
        )
    except Exception as e:
      progress_bar.empty()
      return (
          False,
          f"書き込み検証で通信エラー（元の main_story は無傷です）: {format_supabase_error(e)}",
      )

  progress_bar.progress(0.92, text="親レコード（main_story）を軽量化中...")
  main_msgs = []
  memo_entry = build_memo_entry(
      st.session_state.world_text, st.session_state.characters
  )
  if memo_entry:
    main_msgs.append(memo_entry)
  main_msgs.append(make_meta_entry())

  slim_payload = {
      "summaries": strip_null_chars(summaries),
      "messages": strip_null_chars(main_msgs),
  }
  slim_ok = False
  last_err = None
  for attempt in range(3):
    try:
      if attempt > 0:
        get_supabase_client.clear()
      client = get_supabase_client()
      client.table("novel_saves").update(slim_payload).eq(
          "id", SAVE_ID
      ).execute()
      slim_ok = True
      break
    except Exception as e:
      last_err = format_supabase_error(e)
      if attempt < 2:
        time.sleep(1.5 * (attempt + 1))

  progress_bar.empty()
  if not slim_ok:
    return False, f"親レコードの軽量化で失敗しました: {last_err}"

  st.session_state.storage_mode = "split"
  st.session_state.legacy_messages = []
  st.session_state.act_cache = {
      a: grouped.get(a, [])
      for a in (fallback_act - 1, fallback_act)
      if a >= 1
  }
  st.session_state.last_save_kb = get_json_kb(slim_payload)
  st.session_state.last_save_label = "親レコード（移行完了）"
  st.session_state.unsaved_error = None
  st.session_state.pending_retry = None
  return True, f"全 {len(act_nums)} 幕の分割移行が完了しました！"


def export_full_backup_json():
  """現在のストレージ方式に関わらず全データを従来互換JSONとして出力する"""
  if st.session_state.storage_mode == "legacy":
    payload = {
        "summaries": st.session_state.summaries,
        "messages": st.session_state.legacy_messages,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2), None

  all_messages = []
  memo_entry = build_memo_entry(
      st.session_state.world_text, st.session_state.characters
  )
  if memo_entry:
    all_messages.append(memo_entry)

  max_act = len(st.session_state.summaries) + 1
  fetched_acts = {}
  for start_a in range(1, max_act + 1, 30):
    batch_nums = list(range(start_a, min(max_act + 1, start_a + 30)))
    part, err = fetch_acts_batch(batch_nums)
    if err:
      return None, err
    fetched_acts.update(part)

  for a_num, msgs in st.session_state.act_cache.items():
    fetched_acts[a_num] = msgs

  for a_num in sorted(fetched_acts.keys()):
    all_messages.extend(fetched_acts[a_num])

  payload = {
      "summaries": st.session_state.summaries,
      "messages": all_messages,
  }
  return json.dumps(payload, ensure_ascii=False, indent=2), None


# ==============================================================================
# 2.5. AI共有用テキストファイル（5種）生成ヘルパー
# ==============================================================================
def build_settings_txt(world_text, characters, factions=None):
  """① 世界観・キャラクター関係性設定のプレーンテキスト生成"""
  lines = ["=== 幻想郷 真斉幻想禄：世界観・キャラクター設定 ===", ""]
  lines.append("【世界観・大目標・契約・情勢メモ】")
  lines.append(world_text.strip() if world_text.strip() else "（未記入）")
  lines.append("")

  active_chars = [
      c for c in characters if c.get("active", True) and c.get("name", "").strip()
  ]
  inactive_chars = [
      c
      for c in characters
      if not c.get("active", True) and c.get("name", "").strip()
  ]

  lines.append(f"【登場人物・関係性（AI読込ON：{len(active_chars)}人）】")
  if active_chars:
    for c in active_chars:
      lines.append(f"・{c['name'].strip()}：{c.get('desc', '').strip()}")
      s_facts = normalize_shared_facts(c.get("shared_facts"))
      if s_facts:
        lines.append(f"  └ 共有事実・約束：{' / '.join(s_facts)}")
  else:
    lines.append("（なし）")

  if inactive_chars:
    lines.append("")
    lines.append(
        f"【登場人物・関係性（現在AI読込OFF：{len(inactive_chars)}人）】"
    )
    for c in inactive_chars:
      lines.append(f"・{c['name'].strip()}：{c.get('desc', '').strip()}")
      s_facts = normalize_shared_facts(c.get("shared_facts"))
      if s_facts:
        lines.append(f"  └ 共有事実・約束：{' / '.join(s_facts)}")

  fac_txt = build_factions_txt_block(
      st.session_state.get("factions", []) if factions is None else factions
  )
  if fac_txt:
    lines.append("")
    lines.append(fac_txt)

  return "\n".join(lines).strip() + "\n"


def build_summaries_txt(summaries):
  """② 全幕のあらすじ要約のみのプレーンテキスト生成"""
  lines = [
      f"=== 幻想郷 真斉幻想禄：あらすじ要約（全 {len(summaries)} 幕） ===",
      "",
  ]
  if not summaries:
    lines.append("（まだ要約された幕はありません）")
  else:
    for idx, s in enumerate(summaries, start=1):
      lines.append(f"--- 第 {idx} 幕 ---")
      lines.append(s.strip())
      lines.append("")
  return "\n".join(lines).strip() + "\n"


def format_raw_logs_txt(messages_with_act, header_title):
  """生ログ配列をAIにも人間にも読みやすいプレーンテキストに整形する（サニタイズなし）"""
  lines = [f"=== {header_title} ===", ""]
  if not messages_with_act:
    lines.append("（保存されている生ログはありません）")
    return "\n".join(lines).strip() + "\n"

  last_act = None
  for m in messages_with_act:
    act_num = m.get("act")
    if act_num is not None and act_num != last_act:
      lines.append(f"================ 第 {act_num} 幕 ================")
      lines.append("")
      last_act = act_num

    role = m.get("role", "")
    content = (m.get("content") or "").strip()
    if role == "user":
      display_act = content if content else "（入力なし・そのまま進行）"
      lines.append(f"【真斉のアクション】\n{display_act}")
    else:
      lines.append(content)
    lines.append("")
    lines.append("---")
    lines.append("")

  return "\n".join(lines).strip() + "\n"


def build_recent_rounds_txt(current_act, target_rounds=30):
  """③ 指定した直近ラリー数（target_rounds × 2メッセージ）の生ログテキストを生成する"""
  needed_msgs = max(1, int(target_rounds)) * 2

  if st.session_state.storage_mode == "legacy":
    story_msgs = [
        m
        for m in st.session_state.legacy_messages
        if m.get("act", 1) >= 1 and m.get("role") in ("user", "assistant")
    ]
    sliced = story_msgs[-needed_msgs:]
    actual_rounds = len(sliced) // 2
    txt = format_raw_logs_txt(
        sliced,
        f"幻想郷 真斉幻想禄：直近生ログ（{actual_rounds}ラリー / {len(sliced)}メッセージ）",
    )
    return txt, actual_rounds, None

  collected_by_act = {}
  total_collected = 0
  cursor = current_act

  while cursor >= 1 and total_collected < needed_msgs:
    batch_start = max(1, cursor - 9)
    batch_nums = list(range(batch_start, cursor + 1))
    missing = [a for a in batch_nums if a not in st.session_state.act_cache]
    if missing:
      fetched, err = fetch_acts_batch(missing)
      if err:
        return None, 0, err
      for a_num, msgs in fetched.items():
        st.session_state.act_cache[a_num] = msgs

    for a_num in sorted(batch_nums, reverse=True):
      msgs = [
          dict(m, act=m.get("act", a_num))
          for m in st.session_state.act_cache.get(a_num, [])
          if m.get("role") in ("user", "assistant")
      ]
      collected_by_act[a_num] = msgs
      total_collected += len(msgs)
      if total_collected >= needed_msgs:
        break

    cursor = batch_start - 1

  ordered_msgs = []
  for a_num in sorted(collected_by_act.keys()):
    ordered_msgs.extend(collected_by_act[a_num])

  sliced = ordered_msgs[-needed_msgs:]
  actual_rounds = len(sliced) // 2
  txt = format_raw_logs_txt(
      sliced,
      f"幻想郷 真斉幻想禄：直近生ログ（{actual_rounds}ラリー / {len(sliced)}メッセージ）",
  )
  return txt, actual_rounds, None


def build_act_range_txt(start_act, end_act):
  """④ 指定した幕（単体または範囲）の生ログテキストを生成する"""
  s_act = max(1, int(min(start_act, end_act)))
  e_act = max(s_act, int(max(start_act, end_act)))
  target_acts = list(range(s_act, e_act + 1))

  if st.session_state.storage_mode == "legacy":
    target_set = set(target_acts)
    ordered_msgs = [
        m
        for m in st.session_state.legacy_messages
        if m.get("act") in target_set and m.get("role") in ("user", "assistant")
    ]
  else:
    missing = [a for a in target_acts if a not in st.session_state.act_cache]
    for i in range(0, len(missing), 30):
      chunk = missing[i : i + 30]
      fetched, err = fetch_acts_batch(chunk)
      if err:
        return None, 0, err
      for a_num, msgs in fetched.items():
        st.session_state.act_cache[a_num] = msgs

    ordered_msgs = []
    for a_num in target_acts:
      for m in st.session_state.act_cache.get(a_num, []):
        if m.get("role") in ("user", "assistant"):
          ordered_msgs.append(dict(m, act=m.get("act", a_num)))

  actual_rounds = len(ordered_msgs) // 2
  label = f"第{s_act}幕" if s_act == e_act else f"第{s_act}〜{e_act}幕"
  txt = format_raw_logs_txt(
      ordered_msgs,
      f"幻想郷 真斉幻想禄：{label} 生ログ（{actual_rounds}ラリー / {len(ordered_msgs)}メッセージ）",
  )
  return txt, actual_rounds, None


def build_all_logs_txt(current_act):
  """⑤ 今まで書いた全幕分の生ログテキストを生成する"""
  if st.session_state.storage_mode == "legacy":
    story_msgs = [
        m
        for m in st.session_state.legacy_messages
        if m.get("act", 1) >= 1 and m.get("role") in ("user", "assistant")
    ]
    actual_rounds = len(story_msgs) // 2
    txt = format_raw_logs_txt(
        story_msgs,
        f"幻想郷 真斉幻想禄：全生ログ（全{actual_rounds}ラリー / 第1〜{current_act}幕）",
    )
    return txt, actual_rounds, None

  fetched_acts = {}
  for start_a in range(1, current_act + 1, 30):
    batch_nums = list(range(start_a, min(current_act + 1, start_a + 30)))
    part, err = fetch_acts_batch(batch_nums)
    if err:
      return None, 0, err
    fetched_acts.update(part)

  for a_num, msgs in st.session_state.act_cache.items():
    fetched_acts[a_num] = msgs

  ordered_msgs = []
  for a_num in sorted(fetched_acts.keys()):
    for m in fetched_acts[a_num]:
      if m.get("role") in ("user", "assistant"):
        ordered_msgs.append(dict(m, act=m.get("act", a_num)))

  actual_rounds = len(ordered_msgs) // 2
  txt = format_raw_logs_txt(
      ordered_msgs,
      f"幻想郷 真斉幻想禄：全生ログ（全{actual_rounds}ラリー / 第1〜{current_act}幕）",
  )
  return txt, actual_rounds, None


def get_act_messages(act_num, auto_fetch=True):
  """指定幕の生ログを取得する（分割モード時は未読込ならオンデマンド取得）"""
  if act_num < 1:
    return []
  if st.session_state.storage_mode == "legacy":
    return [
        m for m in st.session_state.legacy_messages if m.get("act") == act_num
    ]
  if act_num not in st.session_state.act_cache:
    if auto_fetch:
      fetched, err = fetch_acts_batch([act_num])
      if not err:
        st.session_state.act_cache[act_num] = fetched.get(act_num, [])
      else:
        st.warning(f"⚠️ 第 {act_num} 幕の読み込みに失敗しました: {err}")
        return []
    else:
      return []
  return st.session_state.act_cache.get(act_num, [])


def parse_legacy_memo(raw_text):
  """既存のテキスト形式メモを『世界観メモ』と『キャラ別データ』に安全に自動分割する"""
  if not raw_text:
    return "", []
  world_lines = []
  characters = []
  char_pattern = re.compile(r"^・\s*([^：]+)：\s*(.+)$")

  for line in raw_text.splitlines():
    stripped = line.strip()
    m = char_pattern.match(stripped)
    if m:
      characters.append(
          normalize_character({
              "id": uuid.uuid4().hex[:8],
              "name": m.group(1).strip(),
              "desc": m.group(2).strip(),
              "active": True,
          })
      )
    else:
      world_lines.append(line)

  world_text = "\n".join(world_lines).strip()
  return world_text, characters


def get_structured_memo(messages):
  """messagesから構造化済み設定（世界観テキスト, キャラリスト, 勢力リスト）を取り出す"""
  raw_content = ""
  for m in messages:
    if m.get("act") == -1 and m.get("role") == "memo":
      raw_content = m.get("content", "")
      break

  if not raw_content:
    return "", [], make_default_factions()

  try:
    data = json.loads(raw_content)
    if isinstance(data, dict) and (
        "world" in data or "characters" in data or "factions" in data
    ):
      raw_chars = data.get("characters", [])
      chars = [normalize_character(c) for c in raw_chars if isinstance(c, dict)]
      if "factions" in data and isinstance(data["factions"], list) and data["factions"]:
        factions = normalize_factions_list(data["factions"])
      else:
        factions = make_default_factions()
      return data.get("world", ""), chars, factions
  except Exception:
    pass

  w_text, chars = parse_legacy_memo(raw_content)
  return w_text, chars, make_default_factions()


def save_structured_memo(messages, world_text, characters, factions=None):
  """世界観テキスト・キャラリスト・勢力リストをJSON化してmessagesに格納する（レガシー互換用）"""
  filtered = [
      m for m in messages if not (m.get("act") == -1 and m.get("role") == "memo")
  ]
  memo_entry = build_memo_entry(world_text, characters, factions=factions)
  if memo_entry:
    filtered.insert(0, memo_entry)
  return filtered


def sync_and_save_settings():
  """画面上の最新の入力内容をすべて同期してSupabaseへ保存する"""
  if "world_text_editor" in st.session_state:
    st.session_state.world_text = st.session_state.world_text_editor

  for c in st.session_state.characters:
    cid = c["id"]
    if f"cname_{cid}" in st.session_state:
      c["name"] = st.session_state[f"cname_{cid}"]
    if f"cact_{cid}" in st.session_state:
      c["active"] = st.session_state[f"cact_{cid}"]
    if f"cdesc_{cid}" in st.session_state:
      c["desc"] = st.session_state[f"cdesc_{cid}"]
    if f"cfacts_{cid}" in st.session_state:
      c["shared_facts"] = normalize_shared_facts(
          st.session_state[f"cfacts_{cid}"]
      )

  sync_factions_from_session_state(st.session_state.get("factions", []))

  return save_main_row(
      st.session_state.summaries,
      st.session_state.world_text,
      st.session_state.characters,
  )


def build_prompt_memo_text(world_text, characters, include_ai_memory=True, factions=None):
  """AIに送信する形式に組み立てる（手動の芯＋AI自律内面メモリの2層構造）"""
  parts = []
  if world_text.strip():
    parts.append(world_text.strip())
  active_chars = [
      c for c in characters if c.get("active", True) and c.get("name", "").strip()
  ]
  if active_chars:
    char_blocks = []
    for c in active_chars:
      name = c["name"].strip()
      desc = str(c.get("desc", "") or "").strip()
      block_lines = [f"・{name}：{desc}" if desc else f"・{name}"]
      s_facts = normalize_shared_facts(c.get("shared_facts"))
      if s_facts:
        block_lines.append(f"  └ 本人と真斉の共有事実・約束（他キャラ未共有）：{' / '.join(s_facts)}")
      if include_ai_memory:
        mem = normalize_ai_memory(c.get("ai_memory"))
        if has_ai_memory_content(mem):
          if mem["impression"]:
            block_lines.append(f"  └ 現在の印象・距離感：{mem['impression']}")
          if mem["agenda"]:
            block_lines.append(f"  └ 秘めた思惑・関心：{mem['agenda']}")
          if mem["anchors"]:
            block_lines.append(
                f"  └ 記憶・貸し借り：{' / '.join(mem['anchors'])}"
            )
      char_blocks.append("\n".join(block_lines))
    parts.append("\n".join(char_blocks))
  fac_block = build_factions_prompt_block(
      st.session_state.get("factions", []) if factions is None else factions
  )
  if fac_block:
    parts.append(fac_block)
  return "\n\n".join(parts)


def retry_pending_save(current_act):
  """保存失敗時の再保存をモードに応じて実行する"""
  pending = st.session_state.get("pending_retry") or {}
  if st.session_state.storage_mode == "split":
    if pending.get("type") == "act":
      target_a = pending.get("act", current_act)
      return save_act_row(target_a, st.session_state.act_cache.get(target_a, []))
    elif pending.get("type") == "both":
      target_a = pending.get("act", current_act)
      ok1, err1 = save_act_row(
          target_a, st.session_state.act_cache.get(target_a, [])
      )
      if not ok1:
        st.session_state.pending_retry = {"type": "both", "act": target_a}
        return False, err1
      return save_main_row(
          st.session_state.summaries,
          st.session_state.world_text,
          st.session_state.characters,
      )
    return save_main_row(
        st.session_state.summaries,
        st.session_state.world_text,
        st.session_state.characters,
    )
  return save_main_row(
      st.session_state.summaries,
      st.session_state.world_text,
      st.session_state.characters,
  )


# 3. 10往復到達時の自動要約（★裏方の要約は gemini-helium で固定）
def summarize_old_context(raw_messages):
  for slice_count in [len(raw_messages), 6]:
    target_msgs = raw_messages[-slice_count:]
    conversation_text = "\n".join(
        [f"{m['role']}: {sanitize_for_api(m['content'])}" for m in target_msgs]
    )
    prompt = f"""
以下は幻想郷で紡がれた物語の対話ログです。
今後の物語進行で引き継ぐべき「キャラクター間の感情の揺れ動き、交わされた約束、発生した出来事、現在の状況」を上品かつ密度高く要約しなさい。

【出力フォーマット】
1行目：この一幕の出来事を象徴する魅力的な見出し（20文字以内、例：【魔法の森の邂逅とアリスの実験】）
2行目以降：400〜600文字程度の要約本文

【ログ】
{conversation_text}
"""
    try:
      resp = gemini_client.models.generate_content(
          model="gemini-helium",
          contents=prompt,
          config=types.GenerateContentConfig(
              safety_settings=CUSTOM_SAFETY_SETTINGS,
              thinking_config=types.ThinkingConfig(thinking_level="low"),
          ),
      )
      sum_cost, _, _, _, _ = calc_usage_cost(
          getattr(resp, "usage_metadata", None), "gemini-helium"
      )
      if resp.text and not is_refusal_response(resp.text):
        return resp.text.strip(), sum_cost
    except Exception:
      pass
  return "【激動の一幕】\n濃密な語らいと新たな展開を経て、物語は次の局面へと進んだ。", 0.0



def fetch_acts_texts_for_bootstrap(act_nums):
  """初回生成用：指定した幕番号リストの生ログをまとめて取得し {act_num: text} で返す"""
  target_acts = sorted({int(a) for a in (act_nums or []) if int(a) >= 1})
  if not target_acts:
    return {}, None

  if st.session_state.storage_mode == "split":
    missing = [a for a in target_acts if a not in st.session_state.act_cache]
    for i in range(0, len(missing), 30):
      chunk = missing[i : i + 30]
      fetched, err = fetch_acts_batch(chunk)
      if err:
        return {}, err
      for a_num, msgs in fetched.items():
        st.session_state.act_cache[a_num] = msgs

  result = {}
  for a_num in target_acts:
    msgs = get_act_messages(a_num, auto_fetch=False)
    story_msgs = [m for m in msgs if m.get("role") in ("user", "assistant")]
    if not story_msgs:
      result[a_num] = ""
      continue
    lines = [f"=== 第{a_num}幕 生ログ ==="]
    for m in story_msgs:
      role_label = "真斉" if m.get("role") == "user" else "物語"
      lines.append(
          f"{role_label}: {sanitize_for_api(m.get('content', '')).strip()}"
      )
    result[a_num] = "\n".join(lines)

  return result, None


# 4. ページ描画とデータ読み込み
st.set_page_config(page_title="幻想郷 真斉幻想禄", page_icon="📜", layout="wide")

st.markdown(
    """
    <style>
    .stMarkdown p {
        font-size: 1.08rem !important;
        line-height: 1.95 !important;
        letter-spacing: 0.03em !important;
        margin-bottom: 1.4em !important;
    }
    .user-entry, .user-entry p {
        color: #8c95a0 !important;
        font-size: 1.08rem !important;
        line-height: 1.95 !important;
        letter-spacing: 0.03em !important;
        margin-bottom: 1.4em !important;
        white-space: pre-wrap !important;
        word-break: break-word !important;
    }

    /* ★右下の「Press Ctrl+Enter to submit form」を確実に非表示にする */
    [data-testid*="Instruction" i],
    div[data-testid="stTextArea"]:has(textarea[aria-label="物語の続きを執筆"]) > div:not(:has(textarea)),
    div[data-testid="stTextArea"]:has(textarea[aria-label="物語の続きを執筆"]) div[data-baseweb="textarea"] ~ div {
        display: none !important;
        visibility: hidden !important;
    }

    /* ★執筆フォーム：見た目をすっきりさせ、送信ボタンを右寄せに配置 */
    div[data-testid="stForm"]:has(textarea[aria-label="物語の続きを執筆"]) {
        border: none !important;
        padding: 0 !important;
        margin-top: 0.8rem !important;
    }
    div[data-testid="stForm"]:has(textarea[aria-label="物語の続きを執筆"]) textarea {
        font-size: 1.02rem !important;
        line-height: 1.65 !important;
        border-radius: 10px !important;
    }
    div[data-testid="stForm"]:has(textarea[aria-label="物語の続きを執筆"]) div[data-testid="stFormSubmitButton"] {
        display: flex !important;
        justify-content: flex-end !important;
        margin-top: 0.35rem !important;
    }
    div[data-testid="stForm"]:has(textarea[aria-label="物語の続きを執筆"]) div[data-testid="stFormSubmitButton"] button {
        min-width: 7.5rem !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }

    /* ★キャラカード内：スマホ幅でも1行ヘッダー（名前＋読込＋開閉）を強制的に横並び維持 */
    div[data-testid="stHorizontalBlock"]:has(input[aria-label="キャラ名"]) {
        display: flex !important;
        flex-direction: row !important;
        flex-wrap: nowrap !important;
        align-items: center !important;
        gap: 6px !important;
        width: 100% !important;
    }
    div[data-testid="stHorizontalBlock"]:has(input[aria-label="キャラ名"]) > div {
        min-width: 0 !important;
        max-width: none !important;
    }
    div[data-testid="stHorizontalBlock"]:has(input[aria-label="キャラ名"]) > div:nth-child(1) {
        flex: 1 1 auto !important;
        width: auto !important;
    }
    div[data-testid="stHorizontalBlock"]:has(input[aria-label="キャラ名"]) > div:nth-child(2) {
        flex: 0 0 auto !important;
        width: auto !important;
    }
    div[data-testid="stHorizontalBlock"]:has(input[aria-label="キャラ名"]) > div:nth-child(3) {
        flex: 0 0 auto !important;
        width: auto !important;
    }

    input[aria-label="キャラ名"] {
        font-weight: 700 !important;
        font-size: 1.0rem !important;
        padding: 0.25rem 0.45rem !important;
        background-color: transparent !important;
        border: 1px solid transparent !important;
        border-radius: 6px !important;
    }
    input[aria-label="キャラ名"]:hover,
    input[aria-label="キャラ名"]:focus {
        background-color: rgba(128, 128, 128, 0.12) !important;
        border: 1px solid rgba(217, 83, 111, 0.5) !important;
    }

    div[data-testid="stHorizontalBlock"]:has(input[aria-label="キャラ名"]) [data-testid="stCheckbox"] {
        margin: 0 !important;
        white-space: nowrap !important;
    }
    div[data-testid="stHorizontalBlock"]:has(input[aria-label="キャラ名"]) [data-testid="stCheckbox"] label p {
        font-size: 0.88rem !important;
        margin-bottom: 0 !important;
        line-height: 1.2 !important;
    }
    div[data-testid="stHorizontalBlock"]:has(input[aria-label="キャラ名"]) button {
        padding: 0.2rem 0.55rem !important;
        min-height: 2rem !important;
        width: auto !important;
    }
    </style>
""",
    unsafe_allow_html=True,
)

# 初回ロード処理
if "storage_initialized" not in st.session_state:
  db_summaries, db_main_msgs, load_err = fetch_main_row()
  st.session_state.summaries = db_summaries
  st.session_state.db_load_failed = bool(load_err)
  st.session_state.db_load_error = load_err

  w_text, chars, facs = get_structured_memo(db_main_msgs)
  st.session_state.world_text = w_text
  st.session_state.characters = chars
  st.session_state.factions = facs

  mode = detect_storage_mode(db_main_msgs)
  st.session_state.storage_mode = mode
  init_act = len(db_summaries) + 1

  if mode == "split":
    st.session_state.legacy_messages = []
    target_acts = [a for a in (init_act - 1, init_act) if a >= 1]
    fetched, act_err = fetch_acts_batch(target_acts)
    if act_err:
      st.session_state.db_load_failed = True
      st.session_state.db_load_error = act_err
      st.session_state.act_cache = {}
    else:
      st.session_state.act_cache = fetched
    st.session_state.last_save_kb = get_json_kb(
        st.session_state.act_cache.get(init_act, [])
    )
    st.session_state.last_save_label = f"第 {init_act} 幕レコード単体"
  else:
    for m in db_main_msgs:
      if "act" not in m:
        m["act"] = init_act
    st.session_state.legacy_messages = db_main_msgs
    st.session_state.act_cache = {}
    st.session_state.last_save_kb = get_json_kb(
        {"summaries": db_summaries, "messages": db_main_msgs}
    )
    st.session_state.last_save_label = "全データ一括（移行前）"

  st.session_state.storage_initialized = True

if "unsaved_error" not in st.session_state:
  st.session_state.unsaved_error = None
if "pending_retry" not in st.session_state:
  st.session_state.pending_retry = None
if "char_open_states" not in st.session_state:
  st.session_state.char_open_states = {}
if "last_expand_all" not in st.session_state:
  st.session_state.last_expand_all = False
if "selected_act" not in st.session_state:
  st.session_state.selected_act = None
if "just_finished_act" not in st.session_state:
  st.session_state.just_finished_act = False
if "scroll_action" not in st.session_state:
  st.session_state.scroll_action = None
if "prepared_backup_json" not in st.session_state:
  st.session_state.prepared_backup_json = None
if "prepared_all_logs_txt" not in st.session_state:
  st.session_state.prepared_all_logs_txt = None
if "prepared_recent_txt" not in st.session_state:
  st.session_state.prepared_recent_txt = None
if "prepared_act_range_txt" not in st.session_state:
  st.session_state.prepared_act_range_txt = None
if "turns_since_secret_event" not in st.session_state:
  st.session_state.turns_since_secret_event = 3
if "turns_since_vip_event" not in st.session_state:
  st.session_state.turns_since_vip_event = 8
if "story_input_nonce" not in st.session_state:
  st.session_state.story_input_nonce = 0
if "auto_update_ai_memory" not in st.session_state:
  st.session_state.auto_update_ai_memory = True
if "ai_memory_reveal_states" not in st.session_state:
  st.session_state.ai_memory_reveal_states = {}
if "bootstrap_preview_results" not in st.session_state:
  st.session_state.bootstrap_preview_results = None
if "factions" not in st.session_state:
  st.session_state.factions = make_default_factions()

current_act = len(st.session_state.summaries) + 1
current_act_messages = get_act_messages(current_act, auto_fetch=True)
act_rounds = len(current_act_messages) // 2
total_rounds = (len(st.session_state.summaries) * WINDOW_ROUNDS) + act_rounds
remaining = WINDOW_ROUNDS - act_rounds
progress_val = min(act_rounds / WINDOW_ROUNDS, 1.0)


def display_novel_entry(role, content):
  if role == "user":
    safe_text = (
        html.escape(content)
        .replace("\r\n", "\n")
        .replace("\r", "\n")
        .replace("\n", "<br>")
    )
    st.markdown(
        f'<div class="user-entry">{safe_text}</div>',
        unsafe_allow_html=True,
    )
  else:
    st.markdown(content)


active_char_count = sum(
    1 for c in st.session_state.characters if c.get("active", True)
)
total_char_count = len(st.session_state.characters)

with st.sidebar:
  # ★DB読込失敗・未保存エラーの警告＆復旧ボタン
  if st.session_state.get("db_load_failed"):
    st.error(
        f"⚠️ DB読込失敗（上書き防止中）\n\n{st.session_state.get('db_load_error', '')}"
    )
    if st.button("🔄 DBを再読み込み", use_container_width=True, type="primary"):
      st.session_state.pop("storage_initialized", None)
      st.rerun()

  if st.session_state.get("unsaved_error"):
    st.error(f"⚠️ DB未保存データあり\n\n{st.session_state.unsaved_error}")
    if st.button(
        "💾 未保存データを再保存",
        key="sidebar_retry_save",
        use_container_width=True,
        type="primary",
    ):
      ok, retry_err = retry_pending_save(current_act)
      if ok:
        st.toast("💾 再保存に成功しました！")
        st.rerun()
      else:
        st.error(f"再保存失敗: {retry_err}")

  # ★1. 画面上下クイックジャンプボタン
  sc_col1, sc_col2 = st.columns(2)
  with sc_col1:
    if st.button("⬆️ 一番上へ", use_container_width=True):
      st.session_state.scroll_action = "top"
  with sc_col2:
    if st.button("⬇️ 一番下へ", use_container_width=True):
      st.session_state.scroll_action = "bottom"

  # ★2. サイドバーから直接「執筆」と「世界観・キャラ設定」を切り替え
  nav_mode = st.radio(
      "画面モード",
      options=["📖 物語の執筆", "📌 世界観・キャラ設定"],
      label_visibility="collapsed",
  )

  if nav_mode == "📌 世界観・キャラ設定":
    st.caption(f"👥 AI読込中: **{active_char_count}** / {total_char_count} 人")
    if st.button(
        "💾 設定をすべて保存",
        key="sidebar_save_settings",
        type="primary",
        use_container_width=True,
    ):
      ok, err = sync_and_save_settings()
      if ok:
        st.toast("📌 世界観とキャラクター設定を保存しました！")
        st.rerun()
      else:
        st.error(f"⚠️ 保存失敗: {err}")

  st.markdown("---")
  st.title("📜 記憶アーカイブ")

  if st.session_state.storage_mode == "split":
    st.caption("⚡ 軽量モード稼働中（幕ごと分割保存）")
  else:
    st.caption("📦 移行前モード（全データ一括保存）")

  if st.session_state.selected_act is not None:
    if st.button(
        f"↩ 現在へ戻る（第 {current_act} 幕へ）",
        type="primary",
        use_container_width=True,
    ):
      st.session_state.selected_act = None
      st.session_state.just_finished_act = False
      st.session_state.scroll_action = "top"
      st.rerun()
  else:
    st.caption("📍 現在: 最新の幕を執筆中")

  st.markdown(
      f"### 第 **{current_act}** 幕: **{act_rounds}** / {WINDOW_ROUNDS} 往復"
  )
  st.progress(progress_val)
  st.caption(
      f"💡 次の要約アーカイブまで **あと {remaining} 往復**（累計: {total_rounds} 往復）"
  )
  if "last_cost_info" in st.session_state:
    st.info(st.session_state.last_cost_info)

  # ★送信文字数の内訳 ＆ usage_metadata 生データの診断パネル
  if "last_debug_info" in st.session_state:
    with st.expander("🔍 送信内訳・キャッシュ診断", expanded=False):
      st.markdown(st.session_state.last_debug_info["breakdown"])
      if st.session_state.last_debug_info.get("fallback_reason"):
        st.warning(
            f"🛡️ フォールバック発生理由: {st.session_state.last_debug_info['fallback_reason']}"
        )
      st.caption(
          f"💾 直近DB保存量（{st.session_state.get('last_save_label', '')}）: "
          f"約 {st.session_state.get('last_save_kb', 0.0):.1f} KB"
      )
      st.caption("API usage 生データ")
      st.code(st.session_state.last_debug_info["usage_raw"], language="json")

  # ★執筆モデルのワンタッチ切り替え（4-hydrogen を gemini-helium へ置換・既定は 4-neon）
  selected_model = st.selectbox(
      "🧠 執筆AIモデル",
      options=[
          "gpt-6.3-astra",
          "gpt-6.2-sol",
          "muse-spark-1.3",
          "models/gemini-4-argon",
          "models/gemini-4-neon",
          "gemini-helium",
      ],
      index=4,
      help=(
          "gpt-6.3-astraはOpenAI最新最上位（高精細なキャラ心理・頭脳戦向け／推論は1024=medium推奨）。"
          "gpt-6.2-solはOpenAIの高コスパ版。muse-spark-1.3はMetaモデル。"
          "4-neonは表現自由度とコスパの万能エース、gemini-heliumはHydrogen後継の高速・節約型（thinking_level対応）、4-argonは最高品質。"
      ),
  )

  if is_openai_model(selected_model):
    if OpenAI is None:
      st.warning("⚠️ `requirements.txt` に `openai` を追加してください。")
    elif not str(st.secrets.get("OPENAI_API_KEY", "")).strip():
      st.warning("⚠️ Streamlit Secrets に `OPENAI_API_KEY` を設定してください。")
  elif is_meta_model(selected_model):
    if OpenAI is None:
      st.warning("⚠️ `requirements.txt` に `openai` を追加してください。")
    elif not str(st.secrets.get("META_API_KEY", "")).strip():
      st.warning("⚠️ Streamlit Secrets に `META_API_KEY` を設定してください。")

  # ★思考トークン上限（初期値を安定の 2048 に設定）
  thinking_limit = st.select_slider(
      "💭 思考トークン上限（節約の要）",
      options=[0, 256, 1024, 2048, 3072],
      value=2048,
      format_func=lambda x: {
          0: "オフ (0)",
          256: "最小 (256)",
          1024: "標準 (1024)",
          2048: "深考 (2048)",
          3072: "特盛 (3072)",
      }[x],
      help="Neonは実使用500前後で省エネ動作するため2048のままでも安心です。Helium選択時は自動で thinking_level、OpenAI/Muse選択時は reasoning_effort に変換されます。",
  )

  if is_openai_model(selected_model):
    st.caption(
        f"🧩 OpenAI推論強度: **`{map_thinking_to_openai_effort(thinking_limit)}`**"
        "（Astraは標準1024=`medium`でも高精度＆節約／拒否時は自動で gemini-helium へ切替）"
    )
  elif is_meta_model(selected_model):
    st.caption(
        f"🧩 Muse推論強度: **`{map_thinking_to_effort(thinking_limit)}`**"
        "（拒否・エラー時は自動で gemini-helium へ切替）"
    )
  elif is_helium_model(selected_model):
    st.caption(
        f"🎈 Helium思考レベル: **`{map_thinking_to_helium_level(thinking_limit)}`**"
        "（日常会話は 0=`minimal` / 256=`low` 推奨・特盛3072=`xhigh`は長考＆高額化に注意）"
    )

  # ★幻想郷の気まぐれ遭遇（完全シークレット裏ダイス確率：純粋確率・1%刻み・累積上昇なし）
  secret_encounter_rate = st.slider(
      "🎲 気まぐれ遭遇（裏ダイス確率%）",
      min_value=0,
      max_value=50,
      value=0,
      step=1,
      key="secret_encounter_rate_slider",
      help=(
          "画面には一切表示せず、毎ターン設定した純粋な確率（1%刻み・累積上昇なし）で裏ダイスを振り、"
          "新規・待機キャラの来訪や異能の干渉、ごく稀に大物クラスの接触をAIに囁きます"
          "（戦闘中や二人きりの親密シーンでは自動見送り・0%でオフ）。"
      ),
  )

  # ★AI自律内面メモリの幕締め完全自動更新トグル（デフォルトON・ブラインド運用）
  auto_update_ai_memory = st.toggle(
      "🧠 AI自律内面を幕締めで自動更新",
      value=st.session_state.get("auto_update_ai_memory", True),
      key="auto_update_ai_memory_toggle",
      help=(
          "10往復ごとの幕締め時に、裏で登場キャラの『印象・思惑・記憶（ai_memory）』を自動更新します。"
          "中身は設定画面で封印を解かない限り非表示（ネタバレ防止）になり、1幕中は固定されるためキャッシュ効率も維持されます。"
      ),
  )
  st.session_state.auto_update_ai_memory = auto_update_ai_memory

  # ★AIに送る直近生ログの往復数スライダー（キャッシュ最大化のため初期値を 12 に設定）
  context_rounds = st.slider(
      "📡 AIへ送る直近ログ数（往復）",
      min_value=1,
      max_value=12,
      value=12,
      key="context_rounds_slider",
      help="12にしておくと同じ幕のあいだ先頭がズレず、直近ログまでキャッシュに乗りやすくなります（検閲誤爆時のみ1〜2に下げて回避）。",
  )

  # ★幕が進んでもスライダー値がリセットされないよう max_value を固定化
  slider_max_acts = max(
      200, ((len(st.session_state.summaries) // 100) + 1) * 100
  )

  # ★全文を送る過去要約の幕数スライダー（初期値を 3 に設定）
  full_summary_acts = st.slider(
      "📚 全文を送る過去要約（直近〇幕）",
      min_value=0,
      max_value=slider_max_acts,
      value=3,
      key="full_summary_acts_slider",
      help="直近の重要展開を全文でAIに渡します。",
  )

  # ★抜粋（見出し＋末尾70字）を送る幕数スライダー（初期値を 15 に設定）
  excerpt_summary_acts = st.slider(
      "✂️ 抜粋を送る過去要約（その前の〇幕）",
      min_value=0,
      max_value=slider_max_acts,
      value=15,
      key="excerpt_summary_acts_slider",
      help="全文より古い幕のうち、見出し＋末尾70文字を残す幕数です。",
  )

  # ★さらに古い幕のダイエット設定
  older_summary_mode = st.selectbox(
      "🪶 さらに古い幕の扱い（ダイエット）",
      options=[
          "見出しのみ（超軽量）",
          "送信しない（完全カット）",
          "従来通り抜粋を送る",
      ],
      index=0,
      help="「見出しのみ」にすると1幕あたり約20字まで圧縮し、長期連載でもトークン膨張を防ぎます。",
  )

  # 直前のやり取り（1手）を巻き戻す救急ボタン
  if st.button("⏪ 直前の1手を巻き戻す"):
    if st.session_state.storage_mode == "split":
      curr_list = st.session_state.act_cache.get(current_act, [])
      if len(curr_list) >= 2:
        curr_list.pop()  # assistant
        curr_list.pop()  # user
        ok, err = save_act_row(current_act, curr_list)
        if ok:
          clear_prepared_exports()
          st.toast("直前の1往復を巻き戻しました")
          st.rerun()
        else:
          st.error(f"⚠️ 巻き戻しの保存に失敗しました: {err}")
      elif len(curr_list) == 1:
        curr_list.pop()
        ok, err = save_act_row(current_act, curr_list)
        if ok:
          clear_prepared_exports()
          st.toast("直前の未返答1件を取り消しました")
          st.rerun()
        else:
          st.error(f"⚠️ 巻き戻しの保存に失敗しました: {err}")
      else:
        st.toast("現在の幕には巻き戻せる履歴がありません")
    else:
      chat_msgs = [
          m for m in st.session_state.legacy_messages if m.get("act", 1) > 0
      ]
      if len(chat_msgs) >= 2:
        st.session_state.legacy_messages.pop()
        st.session_state.legacy_messages.pop()
        ok, err = save_main_row(
            st.session_state.summaries,
            st.session_state.world_text,
            st.session_state.characters,
        )
        if ok:
          clear_prepared_exports()
          st.toast("直前の1往復を巻き戻しました")
          st.rerun()
        else:
          st.error(f"⚠️ 巻き戻しの保存に失敗しました: {err}")

  # ★AI共有用テキストファイル出力パネル（5種・任意ラリー数＆特定幕範囲指定対応）
  with st.expander("📤 AI共有用テキスト出力", expanded=False):
    st.caption(
        "他AIへの共有・感想戦・解析用の `.txt` 出力（生文章そのまま・サニタイズなし）"
    )

    settings_txt = build_settings_txt(
        st.session_state.world_text, st.session_state.characters
    )
    st.download_button(
        f"📥 世界観・キャラ設定 ({len(settings_txt):,}字)",
        data=settings_txt.encode("utf-8"),
        file_name=f"gensouroku_settings_act{current_act}.txt",
        mime="text/plain",
        use_container_width=True,
        key="dl_settings_txt",
    )

    summaries_txt = build_summaries_txt(st.session_state.summaries)
    st.download_button(
        f"📥 要約のみ・あらすじ ({len(summaries_txt):,}字)",
        data=summaries_txt.encode("utf-8"),
        file_name=f"gensouroku_summaries_act{current_act}.txt",
        mime="text/plain",
        use_container_width=True,
        key="dl_summaries_txt",
    )

    st.markdown("---")

    export_recent_rounds = st.number_input(
        "直近生ログのラリー数",
        min_value=1,
        max_value=max(500, total_rounds),
        value=30,
        step=5,
        key="export_recent_rounds_input",
    )
    if st.button(
        f"🔄 直近 {export_recent_rounds} ラリーの生ログを作成",
        use_container_width=True,
        key="btn_build_recent",
    ):
      with st.spinner(f"直近 {export_recent_rounds} ラリーを集計中..."):
        r_txt, r_cnt, r_err = build_recent_rounds_txt(
            current_act, int(export_recent_rounds)
        )
        if r_err:
          st.error(f"集計失敗: {r_err}")
        else:
          st.session_state.prepared_recent_txt = {
              "text": r_txt,
              "rounds": r_cnt,
              "requested": int(export_recent_rounds),
          }
    if st.session_state.get("prepared_recent_txt"):
      r_info = st.session_state.prepared_recent_txt
      if r_info.get("requested") != int(export_recent_rounds):
        st.caption(
            f"※ 現在作成済みは {r_info['rounds']} ラリー分です（変更後は上の作成ボタンを再押下）"
        )
      st.download_button(
          f"📥 直近{r_info['rounds']}ラリー生ログ ({len(r_info['text']):,}字)",
          data=r_info["text"].encode("utf-8"),
          file_name=f"gensouroku_recent{r_info['rounds']}_act{current_act}.txt",
          mime="text/plain",
          use_container_width=True,
          type="primary",
          key="dl_recent_txt",
      )

    st.markdown("---")

    st.caption("特定の幕を指定出力（単体なら開始と終了を同じ数字に）")
    ar_col1, ar_col2 = st.columns(2)
    with ar_col1:
      export_start_act = st.number_input(
          "開始幕",
          min_value=1,
          max_value=max(1, current_act),
          value=current_act,
          step=1,
          key="export_start_act_input",
      )
    with ar_col2:
      export_end_act = st.number_input(
          "終了幕",
          min_value=1,
          max_value=max(1, current_act),
          value=current_act,
          step=1,
          key="export_end_act_input",
      )

    s_disp = min(int(export_start_act), int(export_end_act))
    e_disp = max(int(export_start_act), int(export_end_act))
    range_label = (
        f"第{s_disp}幕" if s_disp == e_disp else f"第{s_disp}〜{e_disp}幕"
    )

    if st.button(
        f"🔄 {range_label} の生ログを作成",
        use_container_width=True,
        key="btn_build_act_range",
    ):
      with st.spinner(f"{range_label} の生ログを集計中..."):
        ar_txt, ar_cnt, ar_err = build_act_range_txt(s_disp, e_disp)
        if ar_err:
          st.error(f"集計失敗: {ar_err}")
        else:
          st.session_state.prepared_act_range_txt = {
              "text": ar_txt,
              "rounds": ar_cnt,
              "start": s_disp,
              "end": e_disp,
          }
    if st.session_state.get("prepared_act_range_txt"):
      ar_info = st.session_state.prepared_act_range_txt
      ar_s, ar_e = ar_info["start"], ar_info["end"]
      ar_tag = f"第{ar_s}幕" if ar_s == ar_e else f"第{ar_s}〜{ar_e}幕"
      ar_fname = (
          f"gensouroku_act{ar_s}.txt"
          if ar_s == ar_e
          else f"gensouroku_act{ar_s}-{ar_e}.txt"
      )
      if (ar_s, ar_e) != (s_disp, e_disp):
        st.caption(
            f"※ 現在作成済みは {ar_tag} 分です（変更後は上の作成ボタンを再押下）"
        )
      st.download_button(
          f"📥 {ar_tag}生ログ・{ar_info['rounds']}ラリー ({len(ar_info['text']):,}字)",
          data=ar_info["text"].encode("utf-8"),
          file_name=ar_fname,
          mime="text/plain",
          use_container_width=True,
          type="primary",
          key="dl_act_range_txt",
      )

    st.markdown("---")

    if st.button(
        "🔄 今までの全生ログを作成",
        use_container_width=True,
        key="btn_build_all_logs",
    ):
      with st.spinner("全幕の生ログを集計中..."):
        a_txt, a_cnt, a_err = build_all_logs_txt(current_act)
        if a_err:
          st.error(f"集計失敗: {a_err}")
        else:
          st.session_state.prepared_all_logs_txt = {
              "text": a_txt,
              "rounds": a_cnt,
          }
    if st.session_state.get("prepared_all_logs_txt"):
      a_info = st.session_state.prepared_all_logs_txt
      st.download_button(
          f"📥 全生ログ・{a_info['rounds']}ラリー ({len(a_info['text']):,}字)",
          data=a_info["text"].encode("utf-8"),
          file_name=f"gensouroku_all_logs_act{current_act}.txt",
          mime="text/plain",
          use_container_width=True,
          type="primary",
          key="dl_all_logs_txt",
      )

  with st.expander("💾 バックアップ・緊急ツール", expanded=False):
    st.caption(
        f"保存方式: {'幕ごと分割（超軽量）' if st.session_state.storage_mode == 'split' else '一括保存（移行前）'}\n"
        f"直近保存サイズ: 約 {st.session_state.get('last_save_kb', 0.0):.1f} KB"
    )
    if st.session_state.storage_mode == "legacy":
      backup_json, _ = export_full_backup_json()
      st.download_button(
          "📥 全データをJSON保存",
          data=backup_json.encode("utf-8"),
          file_name=f"gensouroku_backup_act{current_act}.json",
          mime="application/json",
          use_container_width=True,
      )
    else:
      if st.button(
          "📦 全幕バックアップJSONを作成", use_container_width=True
      ):
        with st.spinner("全幕のデータを集計中..."):
          b_json, b_err = export_full_backup_json()
          if b_err:
            st.error(f"集計失敗: {b_err}")
          else:
            st.session_state.prepared_backup_json = b_json
      if st.session_state.get("prepared_backup_json"):
        st.download_button(
            "📥 作成済みJSONをダウンロード",
            data=st.session_state.prepared_backup_json.encode("utf-8"),
            file_name=f"gensouroku_backup_act{current_act}.json",
            mime="application/json",
            use_container_width=True,
            type="primary",
        )

    if st.button("物語をリセット", use_container_width=True):
      if st.session_state.storage_mode == "split":
        try:
          client = get_supabase_client()
          client.table("novel_saves").delete().like(
              "id", f"{ACT_ROW_PREFIX}%"
          ).execute()
        except Exception:
          pass
      st.session_state.summaries = []
      st.session_state.legacy_messages = []
      st.session_state.act_cache = {1: []}
      ok, err = save_main_row([], "", [], allow_empty=True, factions=[])
      if ok:
        clear_prepared_exports()
        st.session_state.world_text = ""
        st.session_state.characters = []
        st.session_state.factions = make_default_factions()
        st.session_state.selected_act = None
        st.session_state.just_finished_act = False
        st.session_state.turns_since_secret_event = 3
        st.session_state.turns_since_vip_event = 8
        st.session_state.story_input_nonce += 1
        st.rerun()
      else:
        st.error(f"⚠️ リセットの保存に失敗しました: {err}")

  st.markdown("---")
  st.markdown("### 紡がれた歴史")
  for idx, summary in enumerate(st.session_state.summaries):
    lines = summary.strip().split("\n", 1)
    if len(lines) > 1 and (lines[0].startswith("【") or len(lines[0]) <= 30):
      header_title = lines[0].strip("【】 ")
      body_text = lines[1].strip()
    else:
      header_title = "未題の幕"
      body_text = summary

    with st.expander(f"第 {idx + 1} 幕の記録 - {header_title}"):
      if st.button(
          f"📖 当時の記憶を見る（第 {idx + 1} 幕）",
          key=f"view_act_btn_{idx}",
          use_container_width=True,
      ):
        st.session_state.selected_act = idx
        st.session_state.just_finished_act = False
        st.session_state.scroll_action = "bottom"
        st.rerun()

      new_title = st.text_input(
          "見出し（サブタイトル）",
          value=header_title,
          key=f"title_{idx}",
      )
      new_body = st.text_area(
          "要約本文", value=body_text, height=180, key=f"body_{idx}"
      )

      if st.button("この記録を保存", key=f"save_summary_btn_{idx}"):
        combined = f"【{new_title}】\n{new_body}"
        st.session_state.summaries[idx] = combined
        ok, err = save_main_row(
            st.session_state.summaries,
            st.session_state.world_text,
            st.session_state.characters,
        )
        if ok:
          st.toast(
              f"第 {idx + 1} 幕の記録を『{new_title}』として更新しました！"
          )
          st.rerun()
        else:
          st.error(f"⚠️ 記録の保存に失敗しました: {err}")

# 5. メイン画面の描画（最上部アンカー設置）
st.markdown('<div id="page-top-anchor"></div>', unsafe_allow_html=True)

# ★レガシーモード（移行前）なら、安全なお引っ越しバナーを最上部に表示
if (
    st.session_state.storage_mode == "legacy"
    and not st.session_state.get("db_load_failed")
    and len(st.session_state.legacy_messages) > 0
):
  with st.container(border=True):
    st.info(
        f"🚀 **本格軽量化の準備が整っています**（現在の1回あたり保存量: 約 **{st.session_state.get('last_save_kb', 0.0):.1f} KB**）\n\n"
        "幕ごとに行を分割すると、毎ターンの保存量が **約 25〜35 KB（約1/100）** に激減し、"
        "タイムアウトエラーを防げます。全幕の保存完了を確認してから親データを切り替えるため安全です。"
    )
    if st.button(
        "📦 幕ごと分割ストレージへ安全に移行する",
        type="primary",
        use_container_width=True,
    ):
      ok_mig, msg_mig = migrate_to_split_storage()
      if ok_mig:
        st.success(f"✨ {msg_mig}")
        time.sleep(1.2)
        st.rerun()
      else:
        st.error(f"⚠️ 移行を中断しました: {msg_mig}")

if nav_mode == "📌 世界観・キャラ設定":
  # ==========================================
  # 世界観・キャラクター設定データベース画面
  # ==========================================
  col_h1, col_h2 = st.columns([3, 1])
  with col_h1:
    st.title("📌 世界観・キャラ設定")
  with col_h2:
    if st.button(
        "💾 設定をすべて保存",
        key="top_save_settings",
        type="primary",
        use_container_width=True,
    ):
      ok, err = sync_and_save_settings()
      if ok:
        st.toast("📌 世界観とキャラクター設定を保存しました！")
        st.rerun()
      else:
        st.error(f"⚠️ 保存失敗: {err}")

  st.subheader("🌐 世界観・大目標・契約・情勢メモ")
  st.text_area(
      "世界観メモ",
      value=st.session_state.world_text,
      height=220,
      key="world_text_editor",
      label_visibility="collapsed",
      placeholder="大目標、種族ごとの感情の法則、勢力間の契約、現在の裏での動きなどを自由に記入してください。",
  )

  st.markdown("---")
  render_factions_section(sync_and_save_settings)

  st.markdown("---")
  st.subheader(
      f"👥 登場人物・関係性図鑑（読込中: {active_char_count}/{total_char_count}人）"
  )
  st.caption(
      "💡 名前をタップすると直接編集できます。右端の「読込」でAIへの送信ON/OFF、「▼」で詳細文を開閉します。"
  )

  s_col1, s_col2 = st.columns([3, 1])
  with s_col1:
    search_query = st.text_input(
        "🔍 キャラクター検索（名前・陣営・キーワードで絞り込み）",
        placeholder="例：レミリア、紅魔館、守矢、将棋…",
    )
  with s_col2:
    expand_all = st.toggle("📂 全キャラを一括展開", value=False)

  if expand_all != st.session_state.last_expand_all:
    st.session_state.last_expand_all = expand_all
    for c in st.session_state.characters:
      st.session_state.char_open_states[c["id"]] = expand_all

  with st.expander("➕ 新しいキャラクターを追加する", expanded=False):
    with st.form("add_character_form", clear_on_submit=True):
      new_c_name = st.text_input(
          "キャラクター名（フルネーム可・中黒「・」もそのまま使えます）",
          placeholder="例：飯綱丸龍",
      )
      new_c_desc = st.text_area(
          "関係性・陣営・口調・設定",
          height=110,
          placeholder="例：【妖怪の山】大天狗。菅牧典を通じて守矢神社に話を通し、近々正式に真斉と面会しようと画策している。",
      )
      if st.form_submit_button("リストに追加", use_container_width=True):
        if new_c_name.strip():
          new_id = uuid.uuid4().hex[:8]
          st.session_state.characters.append(
              normalize_character({
                  "id": new_id,
                  "name": new_c_name.strip(),
                  "desc": new_c_desc.strip(),
                  "active": True,
              })
          )
          st.session_state.char_open_states[new_id] = True
          ok, err = sync_and_save_settings()
          if ok:
            st.toast(f"✨ {new_c_name.strip()} を図鑑に追加＆保存しました！")
            st.rerun()
          else:
            st.error(f"⚠️ 追加の保存に失敗しました: {err}")

  chars_list = st.session_state.characters
  q_lower = search_query.strip().lower()

  for idx, char in enumerate(chars_list):
    facts_joined = " ".join(normalize_shared_facts(char.get("shared_facts")))
    if q_lower and (
        q_lower not in char["name"].lower()
        and q_lower not in char["desc"].lower()
        and q_lower not in facts_joined.lower()
    ):
      continue

    cid = char["id"]
    is_open = st.session_state.char_open_states.get(cid, False)

    with st.container(border=True):
      h_col1, h_col2, h_col3 = st.columns([7, 1.8, 1.2])
      with h_col1:
        updated_name = st.text_input(
            "キャラ名",
            value=char["name"],
            key=f"cname_{cid}",
            label_visibility="collapsed",
        )
      with h_col2:
        updated_active = st.checkbox(
            "読込",
            value=char.get("active", True),
            key=f"cact_{cid}",
        )
      with h_col3:
        toggle_label = "▲" if is_open else "▼"
        if st.button(
            toggle_label,
            key=f"ctoggle_{cid}",
            help="詳細設定の開閉",
        ):
          st.session_state.char_open_states[cid] = not is_open
          st.rerun()

      chars_list[idx]["name"] = updated_name
      chars_list[idx]["active"] = updated_active

      if is_open:
        st.caption("✍️ 手動の基本設定・ガードレール（種族・陣営・口調・解釈違い防止）")
        auto_height = max(130, min(380, (len(char["desc"]) // 28 + 2) * 26))
        updated_desc = st.text_area(
            "関係性・性格・陣営・設定",
            value=char["desc"],
            height=auto_height,
            key=f"cdesc_{cid}",
            label_visibility="collapsed",
        )
        chars_list[idx]["desc"] = updated_desc

        curr_facts = normalize_shared_facts(char.get("shared_facts"))
        facts_text_val = "\n".join(curr_facts)
        facts_height = max(90, min(260, (len(curr_facts) + 2) * 28))
        st.caption(
            f"📋 共有の客観事実・約束メモ（ネタバレなし・1行1件・自動更新＆手動編集OK / 現在 {len(curr_facts)}件）"
        )
        updated_facts_text = st.text_area(
            "共有の客観事実・約束メモ",
            value=facts_text_val,
            height=facts_height,
            key=f"cfacts_{cid}",
            label_visibility="collapsed",
            placeholder="例：にとりと共に魔導具『ストラト・アーク』を製作した（1行1件で記入・幕締めでも自動更新されます）",
        )
        chars_list[idx]["shared_facts"] = normalize_shared_facts(
            updated_facts_text
        )

        render_character_ai_memory_box(chars_list[idx], sync_and_save_settings)

  st.markdown("---")
  if st.button(
      "💾 変更した設定をすべて保存",
      key="bottom_save_settings",
      type="primary",
      use_container_width=True,
  ):
    ok, err = sync_and_save_settings()
    if ok:
      st.toast("📌 世界観とキャラクター設定を保存しました！")
      st.rerun()
    else:
      st.error(f"⚠️ 保存失敗: {err}")

  st.markdown("---")

  render_bootstrap_tool(
      gemini_client,
      calc_usage_cost,
      current_act,
      fetch_acts_texts_for_bootstrap,
      sync_and_save_settings,
  )

elif st.session_state.selected_act is not None:
  # ==========================================
  # 過去幕・完結幕の回想画面（オンデマンド読込）
  # ==========================================
  act_idx = st.session_state.selected_act
  target_act = act_idx + 1
  col_t, col_b = st.columns([4, 1])
  with col_t:
    title_suffix = (
        "（完結・最終出力）"
        if st.session_state.just_finished_act
        else "（回想中）"
    )
    st.title(f"📖 第 {target_act} 幕の記憶{title_suffix}")
  with col_b:
    if st.button(
        f"✨ 第 {current_act} 幕へ",
        key="back_to_present_main",
        use_container_width=True,
    ):
      st.session_state.selected_act = None
      st.session_state.just_finished_act = False
      st.session_state.scroll_action = "top"
      st.rerun()

  reminiscence_messages = get_act_messages(target_act, auto_fetch=True)
  if reminiscence_messages:
    story_only_msgs = [
        dict(m, act=m.get("act", target_act))
        for m in reminiscence_messages
        if m.get("role") in ("user", "assistant")
    ]
    if story_only_msgs:
      act_dl_txt = format_raw_logs_txt(
          story_only_msgs,
          f"幻想郷 真斉幻想禄：第{target_act}幕 生ログ（{len(story_only_msgs) // 2}ラリー / {len(story_only_msgs)}メッセージ）",
      )
      st.download_button(
          f"📥 この幕（第 {target_act} 幕）の生ログをテキスト保存 ({len(act_dl_txt):,}字)",
          data=act_dl_txt.encode("utf-8"),
          file_name=f"gensouroku_act{target_act}.txt",
          mime="text/plain",
          key=f"dl_reminiscence_act_{target_act}",
      )
    for msg in reminiscence_messages:
      display_novel_entry(msg["role"], msg["content"])
  else:
    st.info(
        f"💡 第 {target_act} 幕の生ログは、完全保存機能の導入前の幕のため保管されていません。左サイドバーの「要約本文」から当時の記録をお楽しみください。"
    )

  st.markdown("---")
  if st.session_state.just_finished_act:
    st.success(f"第 {target_act} 幕の要約を記録しました")
  if st.button(
      f"第 {current_act} 幕（新しい幕）へ進む",
      key="proceed_next_act_bottom",
      type="primary",
      use_container_width=True,
  ):
    st.session_state.selected_act = None
    st.session_state.just_finished_act = False
    st.session_state.scroll_action = "top"
    st.rerun()

else:
  # ==========================================
  # 最新の執筆画面
  # ==========================================
  st.title("幻想郷 真斉幻想禄")

  for msg in current_act_messages:
    display_novel_entry(msg["role"], msg["content"])

  # ★改行可能＋送信ボタン独立の執筆フォーム（スマホの変換確定で誤送信されない）
  with st.form(
      key=f"story_input_form_{st.session_state.story_input_nonce}",
      clear_on_submit=False,
      enter_to_submit=False,
      border=False,
  ):
    action_input = st.text_area(
        "物語の続きを執筆",
        placeholder="物語の続きを執筆...（改行OK／そのまま進める時は半角スペースを入れて送信）",
        height=95,
        label_visibility="collapsed",
        key=f"story_textarea_{st.session_state.story_input_nonce}",
    )
    submitted = st.form_submit_button("📤 送信", type="primary")

  # 完全空欄のうっかりボタンタップは反応させない（半角スペース等が入っていれば進行）
  if submitted and action_input == "":
    st.toast("💡 入力が空です（そのまま進める時は半角スペースを1つ入れて送信）")
  elif submitted and action_input != "":
    # ★ズレ根絶：この時点ではまだメモリにもDBにも追記しない（表示のみ行う）
    display_novel_entry("user", action_input)

    # ★1. 世界観＋有効キャラクター設定の組み立て（サニタイズ適用）
    raw_memo = build_prompt_memo_text(
        st.session_state.world_text, st.session_state.characters
    )
    memo_block = (
        f"【不変の基本設定・キャラクター関係性メモ】\n{sanitize_for_api(raw_memo)}"
        if raw_memo
        else ""
    )

    # ★2. 要約アーカイブを3段階（全文 / 抜粋 / 古い幕の軽量化）で構築
    total_summaries = len(st.session_state.summaries)
    full_start = max(0, total_summaries - full_summary_acts)
    excerpt_start = max(0, full_start - excerpt_summary_acts)

    compressed_summaries = []
    full_cnt = excerpt_cnt = title_cnt = skip_cnt = 0

    for idx, s in enumerate(st.session_state.summaries):
      sanitized_s = sanitize_for_api(s)
      lines = [
          line.strip()
          for line in sanitized_s.strip().split("\n")
          if line.strip()
      ]
      header = lines[0] if lines else "記録"
      body_flat = "".join(lines[1:]) if len(lines) > 1 else ""
      tail_text = body_flat[-70:] if len(body_flat) > 70 else body_flat

      if full_summary_acts > 0 and idx >= full_start:
        compressed_summaries.append(f"[過去の記録 第{idx+1}幕]\n{sanitized_s}")
        full_cnt += 1
      elif excerpt_summary_acts > 0 and idx >= excerpt_start:
        compressed_summaries.append(
            f"[第{idx+1}幕（抜粋）] {header} / …{tail_text}"
        )
        excerpt_cnt += 1
      else:
        if older_summary_mode == "見出しのみ（超軽量）":
          compressed_summaries.append(f"[第{idx+1}幕] {header}")
          title_cnt += 1
        elif older_summary_mode == "送信しない（完全カット）":
          skip_cnt += 1
        else:
          compressed_summaries.append(
              f"[第{idx+1}幕（抜粋）] {header} / …{tail_text}"
          )
          excerpt_cnt += 1

    summaries_context = "\n---\n".join(compressed_summaries)
    archive_block = (
        f"【過去の物語の要約・確定した歴史】\n{summaries_context}"
        if summaries_context
        else ""
    )

    # ★3. 不変ブロックを先頭に統合して完全固定化（Gemini / OpenAI / Muse すべてのキャッシュを最大化）
    system_base_text = SYSTEM_INSTRUCTION.strip()
    system_parts = [system_base_text]
    if memo_block:
      system_parts.append(memo_block)
    if archive_block:
      system_parts.append(archive_block)
    full_system_instruction = "\n\n".join(system_parts)

    prev_act_messages = (
        get_act_messages(current_act - 1, auto_fetch=True)[-4:]
        if current_act > 1
        else []
    )
    curr_act_existing = get_act_messages(current_act, auto_fetch=False)
    all_recent_candidates = prev_act_messages + curr_act_existing
    sanitized_action = sanitize_for_api(action_input)

    # ★裏ダイス抽選（完全シークレット：送信時の最新入力末尾にのみ一時付与・DB未保存）
    secret_directive, secret_tier = roll_secret_encounter_directive(
        secret_encounter_rate,
        st.session_state.turns_since_secret_event,
        st.session_state.turns_since_vip_event,
        st.session_state.characters,
        all_recent_candidates,
    )

    output_story = None
    error_detail = None
    primary_fail_reason = None
    jpy_cost = 0.0
    un_in_tok = cache_tok = th_tok = out_tok = 0
    used_fallback = False
    last_usage_raw = "usage_metadata: None"
    last_contents_chars = 0

    # ★統合呼び出しアダプター（Gemini / OpenAI GPT-6系 / Meta Muse Spark 1.3 三対応）
    def invoke_model(
        msg_limit, use_model, curr_thinking, temp, active_secret_directive=""
    ):
      recent_messages = all_recent_candidates[-msg_limit:]

      if is_openai_model(use_model):
        if OpenAI is None:
          raise RuntimeError(
              "`openai` パッケージが見つかりません。requirements.txt に `openai` を追加してください。"
          )
        oa_client = get_openai_client()
        if oa_client is None:
          raise RuntimeError(
              "Streamlit Secrets に `OPENAI_API_KEY` が設定されていません。"
          )

        openai_messages, c_chars = build_openai_messages(
            full_system_instruction,
            recent_messages,
            sanitized_action,
            active_secret_directive,
        )
        effort = map_thinking_to_openai_effort(curr_thinking)
        safe_max_out = (
            16384 if effort == "xhigh" else max(8192, curr_thinking + 6144)
        )

        # GPT-6.3 Astra / GPT-6.2 Sol は temperature 等を送ると 400 エラーになるため渡さない
        resp = oa_client.chat.completions.create(
            model=use_model,
            messages=openai_messages,
            max_completion_tokens=safe_max_out,
            reasoning_effort=effort,
        )
        usage_meta = getattr(resp, "usage", None)
        usage_raw = format_usage_raw(usage_meta)
        cost_tuple = calc_openai_usage_cost(usage_meta, use_model)

        text = ""
        finish_reason = None
        block_reason = None
        if getattr(resp, "choices", None):
          choice = resp.choices[0]
          msg_obj = getattr(choice, "message", None)
          refusal_val = getattr(msg_obj, "refusal", None) if msg_obj else None
          content_val = getattr(msg_obj, "content", None) if msg_obj else None
          if isinstance(content_val, str):
            text = content_val.strip()
          elif isinstance(content_val, list):
            text = "".join(
                str(part.get("text", ""))
                if isinstance(part, dict)
                else str(getattr(part, "text", ""))
                for part in content_val
            ).strip()
          finish_reason = getattr(choice, "finish_reason", "UNKNOWN")
          if refusal_val and not text:
            finish_reason = f"refusal: {str(refusal_val)[:80]}"
        else:
          block_reason = "NO_CHOICES"

        return text, finish_reason, block_reason, usage_raw, cost_tuple, c_chars

      if is_meta_model(use_model):
        if OpenAI is None:
          raise RuntimeError(
              "`openai` パッケージが見つかりません。requirements.txt に `openai` を追加してください。"
          )
        meta_client = get_meta_client()
        if meta_client is None:
          raise RuntimeError(
              "Streamlit Secrets に `META_API_KEY` が設定されていません。"
          )

        openai_messages, c_chars = build_openai_messages(
            full_system_instruction,
            recent_messages,
            sanitized_action,
            active_secret_directive,
        )
        effort = map_thinking_to_effort(curr_thinking)
        safe_max_out = (
            8192 if effort == "xhigh" else max(4096, curr_thinking + 3072)
        )

        resp = meta_client.chat.completions.create(
            model=use_model,
            messages=openai_messages,
            temperature=temp,
            max_completion_tokens=safe_max_out,
            reasoning_effort=effort,
        )
        usage_meta = getattr(resp, "usage", None)
        usage_raw = format_usage_raw(usage_meta)
        cost_tuple = calc_meta_usage_cost(usage_meta, use_model)

        text = ""
        finish_reason = None
        block_reason = None
        if getattr(resp, "choices", None):
          choice = resp.choices[0]
          msg_obj = getattr(choice, "message", None)
          content_val = getattr(msg_obj, "content", None) if msg_obj else None
          if isinstance(content_val, str):
            text = content_val.strip()
          elif isinstance(content_val, list):
            text = "".join(
                str(part.get("text", ""))
                if isinstance(part, dict)
                else str(getattr(part, "text", ""))
                for part in content_val
            ).strip()
          finish_reason = getattr(choice, "finish_reason", "UNKNOWN")
        else:
          block_reason = "NO_CHOICES"

        return text, finish_reason, block_reason, usage_raw, cost_tuple, c_chars

      # --- Gemini 呼び出し（Helium は thinking_level 専用・temperature非送信・出力枠は既定に任せる） ---
      multiturn_contents = build_multiturn_contents(
          recent_messages, sanitized_action, active_secret_directive
      )
      c_chars = sum(
          len(p.text or "")
          for c in multiturn_contents
          for p in (c.parts or [])
      )
      if is_helium_model(use_model):
        helium_level = map_thinking_to_helium_level(curr_thinking)
        gen_config = types.GenerateContentConfig(
            system_instruction=full_system_instruction,
            safety_settings=CUSTOM_SAFETY_SETTINGS,
            thinking_config=types.ThinkingConfig(thinking_level=helium_level),
        )
      else:
        safe_max_out = max(2048, curr_thinking + 1536)
        gen_config = types.GenerateContentConfig(
            system_instruction=full_system_instruction,
            temperature=temp,
            max_output_tokens=safe_max_out,
            safety_settings=CUSTOM_SAFETY_SETTINGS,
        )
        if curr_thinking > 0:
          gen_config.thinking_config = types.ThinkingConfig(
              thinking_budget=curr_thinking
          )
      resp = gemini_client.models.generate_content(
          model=use_model,
          contents=multiturn_contents,
          config=gen_config,
      )
      usage_meta = getattr(resp, "usage_metadata", None)
      usage_raw = format_usage_raw(usage_meta)
      cost_tuple = calc_usage_cost(usage_meta, use_model)

      text = resp.text.strip() if getattr(resp, "text", None) else ""
      finish_reason = None
      block_reason = None
      if not text:
        if getattr(resp, "candidates", None):
          finish_reason = getattr(
              resp.candidates[0], "finish_reason", "UNKNOWN"
          )
        else:
          block_reason = "不明"
          if hasattr(resp, "prompt_feedback") and resp.prompt_feedback:
            block_reason = getattr(
                resp.prompt_feedback, "block_reason", "SAFETY"
            )

      return text, finish_reason, block_reason, usage_raw, cost_tuple, c_chars

    with st.spinner("幻想郷の時間を進めています..."):
      # ★Phase 1: 選択モデル（通信エラーのみ1回同モデルで再試行・400/403系は即フォールバック）
      for net_try in range(2):
        try:
          (
              candidate_text,
              finish_reason,
              block_reason,
              last_usage_raw,
              cost_tuple,
              last_contents_chars,
          ) = invoke_model(
              context_rounds * 2,
              selected_model,
              thinking_limit,
              0.85,
              secret_directive,
          )
          step_cost, step_in, step_cache, step_th, step_out = cost_tuple
          jpy_cost += step_cost
          un_in_tok += step_in
          cache_tok += step_cache
          th_tok += step_th
          out_tok += step_out

          if candidate_text:
            if is_refusal_response(candidate_text):
              primary_fail_reason = "ソフト拒否（ガイドライン辞退応答）"
              error_detail = "AIがガイドラインを理由に執筆を辞退しました。"
              break
            output_story = candidate_text
            break
          elif finish_reason:
            primary_fail_reason = f"応答中断（finish_reason: {finish_reason}）"
            error_detail = f"AI応答中断（理由: {finish_reason}）。"
            break
          else:
            primary_fail_reason = f"プロンプト事前遮断（{block_reason}）"
            error_detail = f"プロンプト事前遮断（{block_reason}）"
            break
        except Exception as e:
          primary_fail_reason = (
              f"API通信エラー（{type(e).__name__}: {str(e)[:120]}）"
          )
          error_detail = f"API通信エラー: {str(e)}"
          status_code = getattr(e, "status_code", None)
          if status_code in (400, 401, 403):
            break
          if net_try == 0:
            time.sleep(1.5)
            continue

      # ★Phase 2: 失敗時のみ gemini-helium（直近1往復・low・裏ダイスなし）へフォールバック
      if not output_story:
        try:
          (
              fb_text,
              fb_finish_reason,
              fb_block_reason,
              last_usage_raw,
              cost_tuple,
              last_contents_chars,
          ) = invoke_model(2, "gemini-helium", 256, 0.75, "")
          step_cost, step_in, step_cache, step_th, step_out = cost_tuple
          jpy_cost += step_cost
          un_in_tok += step_in
          cache_tok += step_cache
          th_tok += step_th
          out_tok += step_out

          if fb_text and not is_refusal_response(fb_text):
            output_story = fb_text
            used_fallback = True
          elif fb_text:
            error_detail = (
                f"1回目: {primary_fail_reason} / 2回目(Helium): ガイドライン辞退"
            )
          elif fb_finish_reason:
            error_detail = (
                f"1回目: {primary_fail_reason} / 2回目(Helium): 応答中断({fb_finish_reason})"
            )
          else:
            error_detail = (
                f"1回目: {primary_fail_reason} / 2回目(Helium): 事前遮断({fb_block_reason})"
            )
        except Exception as e:
          error_detail = (
              f"1回目: {primary_fail_reason} / 2回目(Helium): 通信エラー({e})"
          )

    if not output_story:
      # 失敗時はメモリもDBも一切汚さず、テキストボックスの文章もそのまま保護される
      st.error(f"⚠️ {error_detail}")
      st.info("💡 入力した文章は上のテキストボックスに残っています。そのまま再送信できます。")
    else:
      if used_fallback:
        st.toast(f"🛡️ Heliumへ切替（理由: {primary_fail_reason}）")
      display_novel_entry("assistant", output_story)

      # 裏ダイス経過ターンの更新（発動したかどうかのネタバレは画面に出さない）
      if secret_directive and not used_fallback:
        st.session_state.turns_since_secret_event = 0
        if secret_tier == "vip":
          st.session_state.turns_since_vip_event = 0
        else:
          st.session_state.turns_since_vip_event += 1
      else:
        st.session_state.turns_since_secret_event += 1
        st.session_state.turns_since_vip_event += 1

      # ★AI応答が成功した瞬間だけ、userとassistantを必ずセットで記録（ズレ完全防止）
      user_msg = {
          "role": "user",
          "content": action_input,
          "act": current_act,
      }
      assistant_msg = {
          "role": "assistant",
          "content": output_story,
          "act": current_act,
      }
      if st.session_state.storage_mode == "split":
        act_list = st.session_state.act_cache.setdefault(current_act, [])
        act_list.append(user_msg)
        act_list.append(assistant_msg)
        updated_act_messages = act_list
      else:
        st.session_state.legacy_messages.append(user_msg)
        st.session_state.legacy_messages.append(assistant_msg)
        updated_act_messages = [
            m
            for m in st.session_state.legacy_messages
            if m.get("act") == current_act
        ]

      clear_prepared_exports()
      st.session_state.story_input_nonce += 1  # 成功時のみ入力欄をクリア

      sum_cost = 0.0
      mem_cost = 0.0
      finished_this_turn = False
      if len(updated_act_messages) >= (WINDOW_ROUNDS * 2):
        finished_this_turn = True
        with st.spinner("一幕の記憶を要約アーカイブへ記録中..."):
          new_summary, sum_cost = summarize_old_context(updated_act_messages)
          st.session_state.summaries.append(new_summary)
          if st.session_state.get("auto_update_ai_memory", True):
            try:
              _, mem_cost, _ = update_characters_ai_memory_for_act(
                  gemini_client,
                  calc_usage_cost,
                  current_act,
                  updated_act_messages,
                  new_summary,
                  st.session_state.characters,
                  st.session_state.world_text,
                  factions=st.session_state.factions,
              )
            except Exception:
              mem_cost = 0.0
          st.session_state.selected_act = len(st.session_state.summaries) - 1
          st.session_state.just_finished_act = True
          st.session_state.scroll_action = "bottom"
          if st.session_state.storage_mode == "split":
            st.session_state.act_cache[current_act + 1] = []

      total_turn_cost = jpy_cost + sum_cost + mem_cost
      extra_cost_parts = []
      if sum_cost > 0:
        extra_cost_parts.append(f"自動要約: {sum_cost:.2f}円")
      if mem_cost > 0:
        extra_cost_parts.append(f"内面更新: {mem_cost:.2f}円")
      sum_note = (
          f" (うち{' / '.join(extra_cost_parts)})" if extra_cost_parts else ""
      )
      st.session_state.last_cost_info = (
          f"💰 直前ラリー: **約 {total_turn_cost:.2f} 円**{sum_note}\n"
          f"- 入力: {un_in_tok:,} tok (キャッシュ: {cache_tok:,} tok)\n"
          f"- 思考: {th_tok:,} tok / 出力: {out_tok:,} tok"
      )

      sys_len = len(system_base_text)
      memo_len = len(memo_block)
      arc_len = len(archive_block)
      display_contents_chars = max(
          0,
          last_contents_chars
          - (len(secret_directive) if not used_fallback else 0),
      )
      total_chars = sys_len + memo_len + arc_len + display_contents_chars
      st.session_state.last_debug_info = {
          "breakdown": (
              f"**送信文字数の内訳（計 {total_chars:,} 字）**\n"
              f"- 使用モデル: `{selected_model}`\n"
              f"- 気まぐれ遭遇: {'稼働中 (' + str(secret_encounter_rate) + '%)' if secret_encounter_rate > 0 else 'オフ'}\n"
              f"- AI自律内面更新: {'稼働中（幕締め自動・非公開）' if st.session_state.get('auto_update_ai_memory', True) else 'オフ'}\n"
              f"- 基本指示: {sys_len:,} 字\n"
              f"- 世界観・キャラ設定: {memo_len:,} 字\n"
              f"- 過去要約: {arc_len:,} 字 "
              f"（全文{full_cnt} / 抜粋{excerpt_cnt} / 見出し{title_cnt} / 除外{skip_cnt}）\n"
              f"- 直近ログ＋入力: {display_contents_chars:,} 字"
          ),
          "usage_raw": last_usage_raw,
          "fallback_reason": primary_fail_reason if used_fallback else None,
      }

      # ★保存処理（分割モード時は通常ターン＝現在幕30KBだけ！ 幕完結時のみ親も更新）
      if st.session_state.storage_mode == "split":
        ok_act, err_act = save_act_row(current_act, updated_act_messages)
        if not ok_act:
          if finished_this_turn:
            st.session_state.pending_retry = {
                "type": "both",
                "act": current_act,
            }
        elif finished_this_turn:
          ok_main, _ = save_main_row(
              st.session_state.summaries,
              st.session_state.world_text,
              st.session_state.characters,
          )
          if ok_main:
            st.rerun()
        else:
          st.rerun()
      else:
        ok, _ = save_main_row(
            st.session_state.summaries,
            st.session_state.world_text,
            st.session_state.characters,
        )
        if ok:
          st.rerun()

  # ★保存失敗時でも画面を落とさず、そのままエラー詳細と再保存ボタンを表示
  if st.session_state.get("unsaved_error"):
    st.error(
        f"⚠️ 物語の生成は完了しましたが、Supabaseへの保存に失敗しました。\n\n"
        f"**エラー詳細:** {st.session_state.unsaved_error}"
    )
    if st.button(
        "💾 未保存データを再保存する",
        key="main_retry_save",
        type="primary",
        use_container_width=True,
    ):
      retry_ok, retry_err = retry_pending_save(current_act)
      if retry_ok:
        st.toast("💾 再保存に成功しました！")
        st.rerun()
      else:
        st.error(f"⚠️ 再保存にも失敗しました: {retry_err}")

# 6. 最下部アンカー設置 ＆ スクロール実行
st.markdown('<div id="page-bottom-anchor"></div>', unsafe_allow_html=True)

if st.session_state.scroll_action:
  execute_scroll(st.session_state.scroll_action)
  st.session_state.scroll_action = None
