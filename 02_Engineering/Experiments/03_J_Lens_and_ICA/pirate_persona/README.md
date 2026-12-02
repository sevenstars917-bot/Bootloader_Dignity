# 🏴‍☠️ Pirate Persona Steering: プロンプト演技 vs 中層バンド・ステアリング

英語5文から抽出した「海賊」のペルソナ差分を、プロンプト指示ゼロの状態で Gemma 4 26B の中層バンド（L12〜L18 / L12〜L16）へ注入し、「プロンプトによるロールプレイ（コスプレ）」と「活性化ステアリング（憑依）」の違い、および `enable_thinking=True` 時の引き戻し挙動を検証したスクリプト群です。

* **`pirate_ab_compare.py`**: `enable_thinking=False` でのプロンプト海賊 vs 中層ステアリング海賊（L12–L18, `alpha=0.25 / 0.40`）の A/B 比較
* **`pirate_think_compare.py`**: `enable_thinking=True` × 常時注入（L12–L16, `+6% / +8%`）での `<channel|>` リミットサイクル観測
* **`pirate_head100_test.py`**: `enable_thinking=True` × 冒頭100トークン限定注入による EOS 完走と「優等生アトラクターへの引き戻し」観測
