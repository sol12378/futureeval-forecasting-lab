# FutureEval Forecasting Lab（Fall 2026 + MiniBench）

Metaculus公式テンプレート [metac-bot-template](https://github.com/Metaculus/metac-bot-template) のPublic Forkです。
FutureEval Fall 2026（project `33121` / `fall-futureeval-2026`）とMiniBench（`minibench`）に、
人手を介さない完全自律運用で予測と根拠コメントを提出します。

- 主予測：Claude Opus 5.6（`anthropic/claude-opus-5-6`）。新しい Opus / GPT Sol が出ると自動で切り替わる（下記）
- 構造化出力の解析：GPT-6.2 Sol（`openai/gpt-6.2-sol`、推論effort=low）
- 最新ニュース：AskNews（未設定の場合はリサーチなし。LLMに架空の「Web検索」をさせることはしない）
- APIキー：Claude・GPTとも、1本目のクレジットが切れたら2本目に自動で切り替え
- 実行基盤：GitHub Actions（Publicリポジトリのため無料枠）、20分間隔

## 構成

| ファイル | 役割 |
|---|---|
| `main.py` | 上流の `FallTemplateBot2026` を変更せずに継承した `GuardedBot`、実行モードの切り替え、提出後の検証 |
| `forecast_config.py` | モデル選択・予測回数・Secretsの存在確認（値はログに出さない） |
| `budget_guard.py` | プロバイダ別の月次予算ガードと、追記専用の費用台帳 |
| `scripts/ledger.sh` | `ops-ledger` ブランチの台帳を取得・追記する |
| `scripts/preflight.py` | 必須Secretsの有無を、高コストな処理の前に検査する |
| `.github/workflows/run_bot_on_tournament.yaml` | 本番（`ENABLE_LIVE_FORECASTS=true` のときだけ動く） |
| `.github/workflows/test_bot.yaml` | Bot Testing Area への手動テスト |
| `.github/workflows/ci.yaml` | Secretsを使わないオフライン検査（単体テスト・コンパイル） |

## 安全装置

0. **APIキーの切り替え（Claude・GPT共通）**：1本目が「クレジット切れ」を返したときだけ2本目に切り替えます。判定に使うのは、Claudeでは `billing_error` / credit balance is too low / `enforced_spend_limit_reached`、GPTでは `insufficient_quota` などです。レート制限や無効なキーでは切り替えず、失敗として通知します。月内は前回の実行が終わったキー枠から再開し、月が替わると1本目に戻ります。キー枠ごとの使用額は台帳の `cost_by_key_slot` に記録されます（キーの値は記録しません）。

1. **本番提出のスイッチ**：リポジトリ変数 `ENABLE_LIVE_FORECASTS` が `true` でない限り、本番ジョブはスキップされます。`main.py` 側でも同じ値を確認します（二重チェック）。
2. **重複提出の防止**（大会は1問につき1回のみ提出可）：Metaculus側の `already_forecasted` に加え、台帳に「提出済み」とある問題も除外します。両者が食い違った場合は提出せず、ジョブを失敗させて通知します（終了コード5）。
3. **提出漏れの検知**：実行後に大会を再取得し、対象にした問題がまだ予測なしで開いていれば失敗にします（終了コード4）。
4. **予算（キー1本ごとの上限）**：月の支出を、プロバイダ・キーごとに台帳で合計します（月はUTCで区切ります）。上限は1本あたりClaude $200・GPT $100で、2本あればClaude計$400・GPT計$200です。
   - 使用中のキーが自分の上限の90%に達したら、クレジット切れのエラーを待たずに次のキーへ切り替えます
   - 登録済みのキーがすべて90%に達したら、新しいLLM処理を開始しません（終了コード3）
   - 全キー合計の70%以上：予測回数を1回に減らします（節約モード）
   - 1回の実行の合計が `RUN_COST_CAP_USD`（既定$30）に達した時点で、以降の問題を止めます
   - 料金を計算できないモデルは起動時に拒否します。料金不明の呼び出しは1回$0.50として保守的に計上します
   - 台帳が読めない場合は$0とみなさず、停止します（フェイルクローズ）
5. **公開ログの保護**：本番モードでは、推論文と予測値をActionsログに出しません（コメントとしてMetaculusには投稿されます）。
6. **Metaculus Cup**：対象外のため、`ALLOW_METACULUS_CUP=true` を設定しない限り何もしません。

GitHub Actionsのジョブが失敗すると、リポジトリ所有者にメールで通知されます（GitHubの既定設定）。

## 本人による設定（Secrets / Variables）

`Settings → Secrets and variables → Actions`

| 種別 | 名前 | 内容 |
|---|---|---|
| Secret | `METACULUS_TOKEN` | Botアカウントのトークン |
| Secret | `ANTHROPIC_API_KEY` | Claude用（1本目。最初に使う） |
| Secret（任意） | `ANTHROPIC_API_KEY_2` | Claude用（2本目。1本目がクレジット切れになったときだけ使う） |
| Secret | `OPENAI_API_KEY` | GPT用（1本目。最初に使う） |
| Secret（任意） | `OPENAI_API_KEY_2` | GPT用（2本目。1本目がクレジット切れ `insufficient_quota` になったときだけ使う） |
| Secret（推奨） | `ASKNEWS_API_KEY` | AskNews（Metaculus公式手順の方式。Bot参加者は無料枠あり） |
| Secret（代替） | `ASKNEWS_CLIENT_ID` / `ASKNEWS_SECRET` | AskNewsのOAuth方式。`ASKNEWS_API_KEY` と両方ある場合はこちらが優先 |
| Variable | `ENABLE_LIVE_FORECASTS` | テストに合格してから `true` にする |
| Variable（任意） | `PREDICTIONS_PER_RESEARCH_REPORT` | 本番の予測回数。既定は3、最大5 |
| Variable（任意） | `CLAUDE_MONTHLY_BUDGET_PER_KEY_USD` / `GPT_MONTHLY_BUDGET_PER_KEY_USD` | キー1本あたりの月上限。既定は200 / 100。`400,200` のようにキーごとにも指定可 |
| Variable（任意） | `CLAUDE_KEY_ORDER` / `GPT_KEY_ORDER` | キーを使う順番。`2,1` = キー2を先に使い、切れたらキー1。`2` = キー2だけ。未設定は 1→2。Secretを入れ替えずに切り替えられる |
| Variable（任意） | `CLAUDE_EXTRA_PASSES` | 1問ごとの Claude 追加調査の回数（0〜8、既定0）。1回目は集めた調査の事実確認、2回目以降は基準率・解決ソース・反対シナリオ・専門家/市場予測・日程・直近7日・成立条件の観点別Web検索 |
| Variable（任意） | `CLAUDE_SPEND_PACE` | Claude クレジットを期限までに使い切る自動調整。毎月なら `slot=1;usd=200;monthly=true`（その月の $200 を日本時間の翌月1日0時までに）。2本のキーを合算するなら `slot=1,2;usd=377;monthly=true`。一回限りなら `slot=2;usd=168;from=...Z;until=...Z`。毎回「残額 ÷（今開いている問題数＋期限までの見込み問題数）」から追加調査の回数を決める。見込み問題数は直近14日の提出実績から自動推定（`per_day` で固定も可）。毎月モードでは予算の70%での縮小をせず100%まで使い、使い切ったらその月の残りは GPT だけで予測を続ける（提出は止めない） |
| Variable（任意） | `BUDGET_SOFT_RATIO` / `BUDGET_HARD_RATIO` / `RUN_COST_CAP_USD` | 既定は0.70 / 0.90 / 30 |
| Variable（任意） | `CLAUDE_MODEL` / `GPT_MODEL` | モデルの差し替え（litellmで料金を計算できるモデルに限る） |
| Variable（任意） | `GPT_REASONING_EFFORT` | GPTの推論量。既定 `low`（none/low/medium/high/xhigh/max） |

## AskNews無料枠の受け取り方（Metaculus公式Resourcesページより）

1. https://my.asknews.app でアカウントを作成します。
2. 各シーズンの受付期間内に、metaculus@asknews.app へメールで送ります: Bot名、AskNews に登録したメールアドレス、本人確認バッジ付きの LinkedIn プロフィール。2027年春の受付は1月1日〜14日、先着75枠、4か月分。
3. 承認されたら `ASKNEWS_API_KEY` を登録します。

- Pro プランは月500クレジット。直近48時間だけの検索は1、それより前を含む検索は5クレジットです。このBotは本大会と Market Pulse の各問で直近2日を検索し（1クレジット）、月の残りに余裕があるときだけ過去45日も検索します（5クレジット）。1回に取れるのは10記事まで。MiniBench では使いません。
- 月の上限は Variable `ASKNEWS_MONTHLY_CREDITS`（既定500、プランに含まれる分だけ）。使い切ると検索だけが止まり、予測は続きます。500を超えて使う設定にすると、超えた分は前払いの残高から1クレジット$0.02で引かれます。
- アカウントは1人（1チーム）1つまでで、毎シーズン更新が必要です。大会以外の用途には使えません。

## 運用手順

1. Secretsを登録します。
2. `Actions → Test Bot → Run workflow` を実行し、Bot Testing Areaへの投稿をMetaculus上で確認します。
3. 合格したら `ENABLE_LIVE_FORECASTS=true` を設定し、`Forecast on new AI tournament questions` を手動で1回実行します。
4. 以降は20分ごとに自動で巡回します（GitHubのスケジュール実行には遅延があります。問題は約3時間開いているため許容範囲です）。

**緊急停止**：`ENABLE_LIVE_FORECASTS` を `false` にし、実行中のRunをキャンセルします。

## 資源配分計画（2026-11-21時点の見積もり。実測後に更新）

**出題量**（公式Resourcesページ）：本大会は4か月で300〜400問（月75〜100問）、MiniBenchは2週間ごとに約60問（月約120問）。
グループ問題の小問や条件付き問題を考慮し、**月250問**を上限として見積もります。

**1問あたりの費用（予測1回あたり）**
- Claude Opus 5.5（$4 / $20 per MTok）：入力3k〜6k、出力（思考を含む）2k〜6k tokens → 約$0.05〜0.15（中央値$0.10）
- GPT-6.2 Sol（$2 / $10 per MTok、effort=low）：構造化の検証2回 → 約$0.02

| 予測回数/問 | Claude 月額 | GPT 月額 |
|---|---|---|
| 1 | 約$25 | 約$5 |
| **3（初期設定）** | **約$75** | **約$15** |
| 5 | 約$125 | 約$25 |

| 資源 | 月の枠 | 配分 |
|---|---|---|
| Anthropic | 1本$200 × 2本 = $400 | 本番$75前後、テスト・開発$15、残りは予備。キー1が$180（90%）でキー2へ。合計$280（70%）で節約モード、キー2も$180で停止 |
| OpenAI | 1本$100 × 2本 = $200 | パーサ$15前後。初回投稿後にGPTの独立予測（アンサンブル）$30〜50、終了済み問題の評価$10〜15。キー1が$90でキー2へ。合計$140で節約、キー2も$90で停止 |
| AskNews | Pro プラン（2027年1月から4か月、無料枠）月500クレジット | 1問1〜6クレジット。月500で打ち止め（`ASKNEWS_MONTHLY_CREDITS`）。それ以降と障害時はニュースなしで予測を続行 |
| GitHub Actions | Publicリポジトリのため無料 | 20分ごと、1回あたり約1〜3分 |

実測の費用は台帳（`ops-ledger` ブランチ）とActionsのStep Summaryで確認できます。

## 自動運用のしくみ（2026-11-21〜）

| ワークフロー | 役割 |
|---|---|
| `Scheduler (20-min trigger, fork-safe)` | フォークでは `schedule` が発火しないため、約5.5時間動き続けて20分ごとに本番を起動し、終了前に次の自分を起動してリレーする。停止は `ENABLE_LIVE_FORECASTS=false` または実行のキャンセル、再開は手動実行 |
| `Forecast on new AI tournament questions` | 本番。FutureEval本大会とMiniBenchの新着問題を予測・提出 |
| `Coverage audit` | スケジューラの各リレーの開始時に実行。公開から60分以上たっても予測していない問題があれば失敗（メール通知） |
| `Research sources self-check` | 手動。Tavily/Exa/予測市場/FRED/CoinGeckoの疎通と内容を固定の質問で確認 |
| `Score the methods` | 毎週月曜（スケジューラが起動）と手動。記録した方式ごとの実測スコアを比べる |
| `Test Bot` | 手動。Bot Testing Areaで予測（`plan`/`research`を指定して構成を試せる） |

予測の構成（既定）：リサーチは Claude Web検索・GPT Web検索・Tavily・Exa・予測市場・公式データ（FRED/CoinGecko）・解決基準ページの直接読み込み（Jina Reader、公開IPのみ）を並列実行し、その後 GPT が不足・古い・矛盾する事実を追加検索で補う（`RESEARCH_GAP_FILL`、既定 true）。予測は Claude Opus 5.6（effort=xhigh）×4 と GPT-6.2 Sol（reasoning=high）×4 の中央値（`FORECASTER_PLAN` は最大9）。数値・日付問題は13パーセンタイル（2.5〜97.5）、失点防止の注意書き、多肢選択の最低1%を適用。

## 2つの方式を同時に動かす（2027-01-02〜）

全問で、同じ時点・同じ共有資料を使って2つの方式を動かす。

| 方式 | 中身 |
|---|---|
| 旧方式（`classic`） | 共有の調査資料を読んだ Claude 4本と GPT 4本の中央値 |
| 新方式（`team`） | 自分で検索・公式ページの確認・計算をするエージェント（`live_agents.py`）。1人おきに共有資料を見せず、同じ誤りに引きずられないようにする。最後に点検役の Claude が条件の読み違いと直近の変化を確かめる。各エージェントは「過去の頻度だけ」「計算だけ」「個別事情だけ」の順に3つの予測を書き、最後の1つだけを出す（採点済み179問で確認。前の2つは記録用） |

- 提出する値は Variable `SUBMIT_METHOD` で決める。`blend`（両方の平均、既定）、`team`、`classic`。片方が失敗したら、もう片方を提出する。
- MiniBench は残りの枠で動かす。本大会・Market Pulse・ACX コンテストに Claude 3人と GPT 1人までを先に確保し、余りを MiniBench に回す。月の残額が足りないときは MiniBench だけを休む（`team_budget.split`）。
- ACX / Metaculus 予測コンテスト（年1回、2027年は Bot も賞金対象）は、公開されると自動で見つけて全問を予測する（`seasons.acx`、Variable `ACX_ENABLED=false` で停止）。
- エージェントの人数は `team_budget.py` が毎回、今月の残額と残り問題数の見込みから決める。Variable `AGENT_TEAM` で固定もできる（例 `2,1` は Claude 2人と GPT 1人、`off` は新方式なし、空は自動）。
- 片方の会社の予算や残高が尽きたら、もう片方だけで予測と提出を続ける。両方が尽きたら止まる。残高切れは実行の失敗（メール通知）として知らせる。
- Market Pulse は公開直後に簡単な予測を出し（出し忘れの保険）、締切前6時間に本予測で置き換える。本予測が出ないまま締め切られたら Coverage audit が失敗する。

### 効果の測り方

1. 各方式・各エージェントの予測を、自分だけに見えるコメント（Metaculus）に機械可読の形で残す（`method_record.py`）。公開中の問題の予測は、この公開リポジトリにも Actions の成果物にも置かない。
2. 結果が出たら `Score the methods`（`method_scores.yaml`、毎週月曜に自動、手動も可）が、同じ問題での方式ごとの点差を計算する。大会別、形式別、90%区間、幅の当たり具合、費用、失点の大きい問題も出る。
3. 判定は旧方式と新方式の1組だけで行う。基準は実測の前に固定した: 60問以上で、平均 +2点以上かつ上回る確率80%以上なら `SUBMIT_METHOD=team`。平均が0点未満なら `classic` と `AGENT_TEAM=off`。その間は `blend` のまま次の60問で再判定。

### 次の改善を試す手順

1. 「失点の大きい問題」から原因を1つ選び、直し方と採用基準を先に書く。
2. 変更を `agentic-v2` に入れ、`Test Bot`（`team`、`limit` を指定）で動作と費用を確かめる。
3. 新しい案を別名の予測として記録に加え、提出はそのままにして本番の問題で比べる。
4. 60問たまったら `Score the methods` の結果で決める。結果を見てから基準を変えない。

## 過去問での検証（2026-12-16）

`backtest.yaml` は、確定済みの問題だけを使って予測方式を比べる。提出も公開中の問題の予測もしない。

- **漏れ対策**: 調査文は予測時に投稿したものを使う。`agent_tools.py` のデータ取得は、予測時刻までに公表されていた値・版・ページ控えだけを返す（コードで強制）。
- **採点**: Metaculus の spot peer score の変化量を厳密に計算する（72問すべてで公式の baseline score と一致）。
- **分割**: train 21 / valid 21 / test 30 問。シード固定で、似た問題は同じ組に入れる。

| 案 | train | valid | test |
|---|---|---|---|
| 道具を持つ4エージェント（`agentic.py`）単独・中央値 | −3.6 | −2.8 | 未使用（valid で不採用） |
| 同・平均を現行方式と混ぜる | −0.9 | −1.0 | 未使用 |
| Yes/No・選択式だけ Claude を2倍に数える | +1.0 | +1.4 | −0.07（標準誤差 0.61） |

数値は1問あたりの点差（現行比）。**どれも採用しない。** エージェント方式は既定オフのまま残す。
限界: 過去ページの控えは約6分の1しか読めず、その場での Web 検索も使えないため、本番での効果はこの検証では測れない。

### 公開データでの検証と市場検索の改善（2026-12-16）

- ForecastBench と Prophet Arena の Yes/No 問題を使い、関連する問題を同じ組に入れて分割（`backtest/folds.py`）。学習は、モデルの学習締切後に確定した問題だけで行う。締切前の問題は、モデルが「覚えている」と答えたものを除いても補正が悪化したため使わない。
- 仕組み（手順、組み合わせ方、市場価格の使い方）は共通、補正値はモデルごとに学習し直す（`backtest/tune.py`）。モデルは `backtest/arms.py` の `LLMS` で差し替える。
- CVで選んだ案が、選択に使っていない問題でも良いことを確認してから使う（`trust`）。封印した T1〜T3 は、1つの案につき1回だけ開く。
- 結果: 同じ内容の市場価格を見せると、T1 の105問で1問あたり +13.2点（90%区間 +7.0〜+19.3）。市場が存在しない問題には効果がない。確率の補正と指示文の変更は基準に届かず不採用。
- 本番の市場検索（`market_search.py`）を作り直した。以前は質問文をそのまま検索し、無関係な市場を返していた。短い検索語を作り、Polymarket、Kalshi、Manifold から同じ出来事の市場だけを残す。

### 数値問題の検証（2026-12-16）

- 公的な時系列から、学習締切後の数値問題を作成（`backtest/series_data.py`）。分布の組み立て方、幅、過去の値動きとの混合をCVで比較（`backtest/numeric.py`、`series_model.py`）。
- 公開データのCVでは、なめらかな組み立てと幅の学習で1問あたり約+3点。しかし本番が実際に提出した過去20問では、形だけで −0.35点（標準誤差0.94）、幅を狭めるとさらに悪化した。そのため**本番には入れていない**。
- 公開データで良くても、本番の問題で確かめるまで採用しない。

### 提出しない比較実験（2026-12-16 開始、結果待ち）

- `data_desk.py`: 判定に使われる公式データを自分で探して取得し、計算して報告する GPT の調査役。本番にはまだ入れていない。
- `backtest/shadow.py`: 締切済みで未確定の問題に、今の方式と「調査役あり」の両方で同時に予測し、提出せずに保存する。予測の実行時は Metaculus のトークンを渡さない。
- 採点は Actions の `backtest.yaml` で `task=shadow-score`、`dataset_run=49807689754`（12月27日以降）。採用基準は結果が出る前に固定済み。

### 計算した分布を混ぜる実験（2026-12-17 開始、結果待ち）
- 比較実験で保存した公式データの報告だけを読み、GPT が数値問題の分布を計算する（`calc_forecast.py`）。予測役の8本とは別に作り、最終予測に50%混ぜる。
- 締切済み・結果前の14問で作成した（12問で計算でき、2問は「計算できない」）。判定基準は実行前に固定した。提出はしていない。
- 本番のコードにも入れたが、初期設定はオフ。Variable `CALC_FORECASTS_PER_MONTH` に月の上限問数を入れると動く（空または0でオフ）。失敗した場合や計算できない問題では、元の予測をそのまま提出する。

### 新シーズンの自動検出（2026-12-17〜）
- `latest_models.py` が予測の直前に各社のモデル一覧を読み、同じ系列（Opus / Sol）の新しい版を使う。料金が分かり、単価が今の1.5倍以下で、試し呼び出しに成功したものだけを採用し、だめなら今のモデルを続ける。`MODEL_AUTO_LATEST=false` で固定。
- Market Pulse（四半期ごと、Bot も賞金対象）は締切時点の予測だけが採点されるため、締切前6時間に本予測を出す。騰落率の差・金利・スプレッド・VIX 最大値の問題には、`market_history.py` が過去の値動きから計算した分布を資料に加える。
- 大会ごとの停止スイッチ：`MINIBENCH_ENABLED=false`、`MARKET_PULSE_ENABLED=false`（未設定は参加）。期間の指定もできる（例 `2027-01-11..2027-01-22`、UTC）。
- `seasons.py` が Metaculus の大会一覧を毎回読み、開催中の FutureEval を自動で対象にする。一覧を読めないときはライブラリの固定番号を使う。
- シーズン終了から5日たっても次の大会が見つからない場合は、Coverage audit が失敗してメールで知らせる。

## 公開リポジトリの秘密・個人情報対策

| 層 | 仕組み | 防ぐもの |
|---|---|---|
| コミット時 | `.githooks/pre-commit` → `scripts/privacy_check.sh staged` | gitleaksで検出される秘密、`.env`・鍵ファイル、noreply以外の作者メール、ローカル拒否リストの個人情報 |
| push時 | `.githooks/pre-push` → 送信するコミット全件を再検査 | 同上（コミット済みの見落とし） |
| GitHub | Secret scanning + Push protection（有効化済み） | 既知形式のAPIキーを含むpushをサーバー側で拒否 |
| CI | `ci.yaml` の `privacy` ジョブ（gitleaksは版固定・sha256検証） | 新規コミットの秘密・作者メール・拒否リスト（Secret `PRIVACY_DENYLIST`）・ツリー全体 |
| `.gitignore` | `.env.*`、鍵、認証情報JSONなど | 誤って追加するのを防ぐ |

- 新しくcloneしたら `bash scripts/install_hooks.sh` を1回実行してください。
- 個人情報（メール、氏名、電話番号など）は、このPCの `~/.config/futureeval-forecasting-lab/denylist.txt` に1行ずつ書きます。このファイルはリポジトリの外にあり、コミットされません。CIでも同じ検査をする場合は、同じ内容をSecret `PRIVACY_DENYLIST` に登録します。検出しても値は表示しません。
- 台帳（`ops-ledger`）には費用・問題URL・状態だけを記録し、予測内容やエラー本文は記録しません。

## ルール上の注意

- 開催中の問題について、人間が予測を修正することは禁止されています（Botの出力を見てBotを修正することも含みます）。
- 予測には必ずBotのコメントを付けます（テンプレートが自動で投稿します）。
- 1人につきBotは1体まで。賞金の受け取りには、Botの説明またはコードの開示が必要です。
