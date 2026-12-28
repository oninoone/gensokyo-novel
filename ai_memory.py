"""幻想郷 真斉幻想禄：AI自律内面メモリ（データ管理・幕締め差分更新・ハイブリッド初回生成・ブラインドUI）"""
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

AI_MEMORY_MAX_ANCHORS = 4
AI_MEMORY_MAX_HISTORY = 5


def make_empty_ai_memory():
  return {
      "impression": "",
      "agenda": "",
      "anchors": [],
      "updated_act": 0,
  }


def normalize_ai_memory(mem):
  if not isinstance(mem, dict):
    return make_empty_ai_memory()
  raw_anchors = mem.get("anchors", [])
  if isinstance(raw_anchors, str):
    raw_anchors = [s.strip() for s in re.split(r"[\n/／]+", raw_anchors) if s.strip()]
  elif not isinstance(raw_anchors, list):
    raw_anchors = []
  clean_anchors = [str(a).strip() for a in raw_anchors if str(a).strip()][:AI_MEMORY_MAX_ANCHORS]
  try:
    updated_act = int(mem.get("updated_act", 0) or 0)
  except (TypeError, ValueError):
    updated_act = 0
  return {
      "impression": str(mem.get("impression", "") or "").strip(),
      "agenda": str(mem.get("agenda", "") or "").strip(),
      "anchors": clean_anchors,
      "updated_act": updated_act,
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


def apply_ai_memory_to_character(char_obj, new_mem_dict, act_num):
  """更新前のai_memoryをスナップショット退避してから安全に上書きする"""
  current_mem = normalize_ai_memory(char_obj.get("ai_memory"))
  incoming = normalize_ai_memory(new_mem_dict)
  incoming["updated_act"] = int(act_num)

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


def find_mentioned_characters(characters, text_blob):
  """今回の幕のログや要約に登場・言及された登録済み（読込ON）キャラクターを抽出する（東方キャラのフルネーム・略称対応）"""
  if not text_blob:
    return []
  matched = []
  for c in characters:
    if not c.get("active", True):
      continue
    name = str(c.get("name", "") or "").strip()
    if not name:
      continue
    if name in text_blob:
      matched.append(c)
      continue

    # 1. 記号区切りパーツ（例：レミリア・スカーレット -> レミリア / スカーレット）
    tokens = set()
    for seg in re.split(r"[・\s　（）()【】]+", name):
      seg = seg.strip()
      if len(seg) >= 2:
        tokens.add(seg)
      # 2. 文字種境界分割（例：古明地さとり -> 古明地 / さとり、鈴仙 -> 鈴仙）
      for chunk in re.findall(r"[一-龥々]+|[ァ-ヶー]+|[ぁ-ん]+", seg):
        if len(chunk) >= 2:
          tokens.add(chunk)
        # 3. 4文字以上の漢字フルネームは先頭2字・末尾2字・末尾3字も照合（例：霧雨魔理沙、博麗霊夢、西行寺幽々子）
        if re.fullmatch(r"[一-龥々]{4,}", chunk):
          tokens.add(chunk[:2])
          tokens.add(chunk[-2:])
          if len(chunk) >= 5:
            tokens.add(chunk[-3:])
        # 4. 3文字の漢字名（例：八雲紫、射命丸文など）は先頭2字＋末尾1字の発言・心理パターンで照合
        if re.fullmatch(r"[一-龥々]{3}", chunk):
          tokens.add(chunk[:2])

    hit = any(tok in text_blob for tok in tokens)
    if not hit and re.fullmatch(r"[一-龥々]{3,5}", name):
      # 1文字名キャラ（紫、藍、文、橙など）の台詞・心理描写パターン（誤爆防止のため括弧付きのみ）
      last_ch = name[-1]
      if any(f"{last_ch}{mark}" in text_blob for mark in ("「", "（", "(")):
        hit = True

    if hit:
      matched.append(c)
  return matched


def call_helium_json(gemini_client, calc_usage_cost_fn, prompt, thinking_level="medium"):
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
  """幕締め時に裏で登場キャラのai_memoryを差分更新する（失敗しても物語進行を止めない）"""
  conversation_text = "\n".join(
      [
          f"{m.get('role', '')}: {sanitize_for_api(m.get('content', ''))}"
          for m in raw_messages
      ]
  )
  safe_summary = sanitize_for_api(act_summary or "")
  search_blob = f"{safe_summary}\n{conversation_text}"

  candidates = find_mentioned_characters(characters, search_blob)
  if not candidates:
    return 0, 0.0, None

  char_by_id = {c["id"]: c for c in candidates}
  char_by_name = {c["name"].strip(): c for c in candidates}

  profiles_payload = []
  for c in candidates:
    mem = normalize_ai_memory(c.get("ai_memory"))
    profiles_payload.append({
        "id": c["id"],
        "name": c["name"].strip(),
        "core": sanitize_for_api(c.get("desc", "")).strip(),
        "current_memory": {
            "impression": sanitize_for_api(mem["impression"]),
            "agenda": sanitize_for_api(mem["agenda"]),
            "anchors": [sanitize_for_api(a) for a in mem["anchors"]],
        },
    })

  world_hint = sanitize_for_api(world_text.strip())[:1200] if world_text else ""

  prompt = f"""あなたは東方Project二次創作長編群像劇『真斉幻想禄』の裏方記録官です。
第{act_num}幕のやり取りを踏まえ、登場・関与したキャラクターそれぞれの「内面メモリ（ai_memory）」を、本人の視点から率直かつ現実的に差分更新してください。

【最重要ルール：迎合バイアスの徹底排除】
1. **根拠のない好意・デレの禁止**：今回の幕のログに明確な裏付けがない「急な信頼」「勝手な好意・恋愛感情の補完」「安易な軟化」を固く禁じる。
2. **割り切れない本音を歓迎**：親愛や興味だけでなく、**警戒・呆れ・面白がり・利用価値・気まずさ・借りがある居心地の悪さ・人外としての格の違いや達観・距離を置きたい気分**など、生きた他者としてのリアルな感情をそのまま言語化すること。
3. **変化がなければ更新しない**：今回の幕で名前が出ただけ、あるいは心境・思惑・関係性に特筆すべき動きがなかったキャラクターは、絶対に `updates` 配列に含めないこと（現状維持）。
4. **情報の非対称性の厳守**：そのキャラクター自身が今回の幕で実際に体験・目撃・伝聞したことだけを記録する。別場面の秘密や他人の心中を混ぜてはいけない。
5. **忘却のデザイン**：`anchors` は最大{AI_MEMORY_MAX_ANCHORS}件まで。忘れられない出来事・貸し借り・未回収の約束があれば追加・更新し、上限を超える場合は古い些細な記憶を押し出して忘れさせること（何を覚えていて何を忘れるか自体がそのキャラらしさになる）。
6. **文字量と文体**：各フィールドは簡潔で密度の高い日本語（キャラの内面に寄り添った三人称メモ）で書くこと。
   - `impression`：今の真斉に対する率直な印象・距離感（60〜120文字目安）
   - `agenda`：今ひそかに抱えている思惑・関心事・企み（60〜120文字目安）
   - `anchors`：忘れられない出来事・貸し借り・未回収の約束（文字列の配列、最大{AI_MEMORY_MAX_ANCHORS}件、各30〜70文字目安）

【出力JSONスキーマ（これ以外のキーや説明文は出力しないこと）】
{{
  "updates": [
    {{
      "id": "候補キャラクターのid",
      "name": "キャラクター名",
      "impression": "...",
      "agenda": "...",
      "anchors": ["...", "..."]
    }}
  ]
}}
※更新すべきキャラが0人の場合は {{"updates": []}} を返すこと。

【世界観の前提（抜粋）】
{world_hint}

【今回評価する候補キャラクターと現在のメモリ】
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

  updates = parsed.get("updates", [])
  if not isinstance(updates, list):
    return 0, cost_jpy, None

  updated_count = 0
  for item in updates:
    if not isinstance(item, dict):
      continue
    cid = str(item.get("id", "") or "").strip()
    cname = str(item.get("name", "") or "").strip()
    target_char = char_by_id.get(cid) or char_by_name.get(cname)
    if not target_char:
      continue
    if apply_ai_memory_to_character(target_char, item, act_num):
      updated_count += 1

  return updated_count, cost_jpy, None


def bootstrap_characters_ai_memory_batch(
    gemini_client,
    calc_usage_cost_fn,
    target_chars,
    summaries,
    recent_logs_text,
    world_text,
    current_act,
):
  """ハイブリッド方式（全幕要約＋直近生ログ＋参考用desc）で対象キャラ群の初回ai_memoryを生成する"""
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

  char_specs = [
      {
          "id": c["id"],
          "name": c["name"].strip(),
          "reference_manual_note": sanitize_for_api(c.get("desc", "")).strip(),
      }
      for c in target_chars
  ]
  world_hint = sanitize_for_api(world_text.strip())[:1800] if world_text else ""

  prompt = f"""あなたは東方Project二次創作長編群像劇『真斉幻想禄』の裏方記録官です。
これまでの歴史（全幕の要約）と直近の空気感（直近幕の生ログ）をもとに、指定キャラクターそれぞれの「現在の内面メモリ（ai_memory）」を初回構築してください。

【最重要ルール：バイアス除去とハイブリッド統合】
1. **手動メモの感情記述を鵜呑みにしない**：`reference_manual_note` は従来の人間側メモであり、書き手の願望やバイアスが混じっている可能性がある。種族・陣営・基本性格や客観的事実の参考にはしてよいが、**『真斉への感情・距離感・思惑』は必ず全幕要約と直近生ログの実際のやり取りを最優先して、キャラクター本人の視点から再構築すること**。
2. **迎合バイアスの禁止**：安易に「真斉を信頼している」「好意を抱いている」と美化しない。警戒・呆れ・面白がり・利用価値・気まずさ・人外としての余裕や格の違い・無関心など、割り切れない本音をリアルに書くこと。
3. **直近の温度感を重視**：数十幕前の古い距離感ではなく、「現在の最新時点（第{current_act}幕）」での距離感と今の関心事・企みを中心に据えること。最近出番がないキャラは「最後に接点があった時の印象と、離れている間の距離感」として自然に記録すること。
4. **情報の非対称性の厳守**：そのキャラ本人が劇中で実際に体験・見聞・伝聞したことだけを記録し、他者の秘密を混ぜないこと。
5. **形式と文字量**：
   - `impression`：今の真斉に対する率直な印象・距離感（60〜120文字目安）
   - `agenda`：今ひそかに抱えている思惑・関心事・企み（60〜120文字目安）
   - `anchors`：忘れられない出来事・貸し借り・未回収の約束（文字列配列、最大{AI_MEMORY_MAX_ANCHORS}件、各30〜70文字目安。接点がまだ浅ければ1〜2件でも可）

【出力JSONスキーマ（これ以外のキーや説明文は出力しないこと）】
{{
  "memories": [
    {{
      "id": "対象キャラクターのid",
      "name": "キャラクター名",
      "impression": "...",
      "agenda": "...",
      "anchors": ["...", "..."]
    }}
  ]
}}

【世界観の前提】
{world_hint}

【初回構築の対象キャラクター】
{json.dumps(char_specs, ensure_ascii=False, indent=2)}

【これまでの歴史（全幕の要約）】
{all_summaries_text}

【直近の空気感（直近幕の生ログ）】
{recent_logs_text if recent_logs_text else "（直近の生ログなし）"}
"""

  parsed, cost_jpy, err = call_helium_json(
      gemini_client, calc_usage_cost_fn, prompt, thinking_level="medium"
  )
  if err or not parsed:
    return {}, cost_jpy, err

  items = parsed.get("memories", [])
  if not isinstance(items, list):
    return {}, cost_jpy, "memories配列が見つかりませんでした"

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
      mem = normalize_ai_memory(item)
      mem["updated_act"] = int(current_act)
      results[matched["id"]] = mem

  return results, cost_jpy, None


def render_character_ai_memory_box(char_obj, sync_and_save_fn):
  """キャラカード内のブラインド（ネタバレ防止）AI自律内面メモリUIを描画する"""
  cid = char_obj["id"]
  mem = normalize_ai_memory(char_obj.get("ai_memory"))
  hist = normalize_ai_memory_history(char_obj.get("ai_memory_history"))
  has_mem = has_ai_memory_content(mem)
  status_badge = (
      f"蓄積あり（最終更新: 第{mem['updated_act']}幕 / 履歴{len(hist)}件）"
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
          st.markdown(f"**忘れられない記憶・貸し借り**\n{anchors_md}")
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


def render_bootstrap_tool(
    gemini_client,
    calc_usage_cost_fn,
    current_act,
    collect_recent_fn,
    sync_and_save_fn,
):
  """設定画面最下部のハイブリッド初回生成・検品ツールを描画する"""
  characters = st.session_state.characters
  total_char_count = len(characters)
  mem_filled_cnt = sum(
      1 for c in characters if has_ai_memory_content(c.get("ai_memory"))
  )
  with st.expander(
      f"🧪 AI自律メモリ 初回生成・検品ツール（ハイブリッド方式 / 生成済み: {mem_filled_cnt}/{total_char_count}人）",
      expanded=False,
  ):
    st.caption(
        "これまでの『全幕の要約』＋『直近N幕の生ログ』＋『手動設定（参考資料・感情の鵜呑み禁止）』を使って、"
        "現在の幻想郷の住人たちの本音を初回構築します。本番の一括生成は中身を見せないブラインド方式で保存されます。"
    )
    boot_recent_acts = st.slider(
        "直近の生ログを参照する幕数",
        min_value=0,
        max_value=10,
        value=3,
        key="bootstrap_recent_acts_slider",
        help="直近3〜5幕の生ログを添えることで、歴史の重みと最新の温度感を両立します。",
    )

    active_candidates = [
        c
        for c in characters
        if c.get("active", True) and c.get("name", "").strip()
    ]
    cand_label_map = {f"{c['name']} ({c['id']})": c for c in active_candidates}

    st.markdown("#### 1. テスト検品（1〜2人だけプレビュー生成してバイアス確認）")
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
      with st.spinner("全幕要約と直近生ログからテスト生成中..."):
        recent_txt, r_err = collect_recent_fn(current_act, boot_recent_acts)
        if r_err:
          st.error(f"⚠️ 直近生ログの読み込みに失敗しました: {r_err}")
        else:
          gen_map, gen_cost, g_err = bootstrap_characters_ai_memory_batch(
              gemini_client,
              calc_usage_cost_fn,
              selected_objs,
              st.session_state.summaries,
              recent_txt,
              st.session_state.world_text,
              current_act,
          )
          if g_err:
            st.error(f"⚠️ テスト生成に失敗しました: {g_err}")
          else:
            st.session_state.bootstrap_preview_results = {
                "results": gen_map,
                "cost": gen_cost,
                "act": current_act,
            }

    if st.session_state.get("bootstrap_preview_results"):
      prev_data = st.session_state.bootstrap_preview_results
      st.info(
          f"検品プレビュー生成完了（目安コスト: 約 {prev_data['cost']:.2f} 円）"
          " — 迎合バイアスで全員デレていないか、文量や温度感を確認してください。"
      )
      char_lookup = {c["id"]: c for c in characters}
      for cid, mem in prev_data["results"].items():
        c_name = char_lookup.get(cid, {}).get("name", cid)
        with st.container(border=True):
          st.markdown(f"**{c_name}**")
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
                  char_lookup[cid], mem, prev_data["act"]
              ):
                applied_n += 1
          ok_ap, err_ap = sync_and_save_fn()
          if ok_ap:
            st.session_state.bootstrap_preview_results = None
            st.toast(f"✨ {applied_n}人のAI内面メモリを反映＆保存しました！")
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
        f"対象: AI読込ONのうち **{len(batch_targets)}人**（5人ずつのバッチで生成し、中身は画面に表示せず保存します）"
    )
    if st.button(
        f"🚀 対象 {len(batch_targets)} 人のAI内面をブラインド一括生成＆保存",
        key="btn_bootstrap_all_blind",
        type="primary",
        disabled=(len(batch_targets) == 0),
        use_container_width=True,
    ):
      recent_txt, r_err = collect_recent_fn(current_act, boot_recent_acts)
      if r_err:
        st.error(f"⚠️ 直近生ログの読み込みに失敗しました: {r_err}")
      else:
        prog = st.progress(0.0, text="ハイブリッド初回生成を開始しています...")
        batch_size = 5
        total_t = len(batch_targets)
        total_cost = 0.0
        applied_total = 0
        failed_batches = []
        char_lookup = {c["id"]: c for c in characters}

        for start_i in range(0, total_t, batch_size):
          chunk = batch_targets[start_i : start_i + batch_size]
          done_before = start_i
          prog.progress(
              done_before / max(1, total_t),
              text=f"AI内面メモリ構築中... ({done_before}/{total_t}人 完了)",
          )
          gen_map, b_cost, b_err = bootstrap_characters_ai_memory_batch(
              gemini_client,
              calc_usage_cost_fn,
              chunk,
              st.session_state.summaries,
              recent_txt,
              st.session_state.world_text,
              current_act,
          )
          total_cost += b_cost
          if b_err:
            failed_batches.append(b_err)
          else:
            for cid, mem in gen_map.items():
              if cid in char_lookup:
                if apply_ai_memory_to_character(
                    char_lookup[cid], mem, current_act
                ):
                  applied_total += 1

        prog.progress(0.95, text="Supabaseへブラインド保存中...")
        ok_all, err_all = sync_and_save_fn()
        prog.empty()
        if ok_all:
          msg = f"🔒 {applied_total}人のAI内面メモリをブラインド生成＆保存しました（目安コスト: 約 {total_cost:.2f} 円）"
          if failed_batches:
            st.warning(f"{msg} ※一部バッチ失敗あり: {failed_batches[0]}")
          else:
            st.toast(msg)
          st.rerun()
        else:
          st.error(f"⚠️ 生成は完了しましたがDB保存に失敗しました: {err_all}")
