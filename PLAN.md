# 量子束縛もつれ（PPT状態）のベル非局所性 数値探索プロジェクト設計書

本ドキュメントは、量子情報における「束縛もつれ状態（PPT: Positive Partial Transpose 状態）のベル非局所性」を、**シーソー法（Seesaw Optimization）＋半正定値計画法（SDP, `cvxpy`）**によって再現・検証・数値探索する Python プロジェクト `quantum-bell-explorer` の詳細設計書である。

---

## 1. プロジェクト概要とスコープ

### 1.1 目的
1. **厳密な数値検証基盤の構築**: 複素エルミート行列・可変出力数 POVM・独立した部分転置検証・古典上界の総当たり再計算・補正後の破れ（Repaired Violation）算出を備えた、再現性の高いベル非局所性 SDP 探索基盤を構築する。
2. **先行研究の段階的再現**:
   - **Phase 0**: 2×2 CHSH（制約なし／PPT 制約あり）および非対称出力数（3値＋2値混在）での基盤動作確認。
   - **Phase 1**: プロジェクト直下の [phase1_reference.py](file:///c:/quantum-bell-explorer/phase1_reference.py) を参照データとした $3 \times 3$ PPT 状態によるベル不等式破れ（Pál–Vértesi 2017, arXiv:1704.08600、約 $2.65264 \times 10^{-4}$）の単体検証・摂動回復検証・ブラインド探索。
   - **Phase 2**: $4 \times 4$ PPT ベル不等式破れの再現ベンチマーク（約 $2.10913 \times 10^{-4}$）、および**ベル非局所性に限定した拡張探索**（白色ノイズ耐性解析、別設定・別不等式での PPT 破れ探索）。

### 1.2 スコープ制約
- 対象シナリオは**標準的な二部ベル非局所性（PPT 状態 $\rho_{AB}$ と局所 POVM 測定 $\{A_{a|x}\}, \{B_{b|y}\}$）に限定**する。Prepare-and-Measure（PM）、EPR ステアリング、ネットワーク非局所性などの別シナリオは混在させない。
- Phase 1 の参照データには [phase1_reference.py](file:///c:/quantum-bell-explorer/phase1_reference.py) の `get_measurements(t)` および `find_reference_solution()` のみを使用し、**論文にない参照数値やアンザッツを推測で創作しない**。
- 浮動小数点演算に基づく補正後のベル不等式破れは「厳密保証（Certified）」とは呼ばず、コード・ログ・レポートのすべてにおいて必ず**「補正後の破れ（Repaired Violation）」**として扱う。

---

## 2. 実行環境・負荷管理・ソルバー方針

### 2.1 実行環境の役割分担

| 項目 | ローカル PC（Windows / Ryzen 7 / RAM 16GB） | Google Colab（任意・通常 CPU 基本） |
| :--- | :--- | :--- |
| **主用途** | 開発、単体テスト、Phase 0、Phase 1（単体検証・摂動回復・短時間ブラインド探索） | Phase 1 大量マルチスタート、Phase 2（$d=4$ 再現・拡張探索）の長時間本番探索 |
| **並列数 (`n_jobs`)** | デフォルト `1`（推奨上限 `2`）。ノート PC の発熱・消耗・メモリ圧迫を防止 | ランタイム割当コア数に応じて設定（通常 `2`〜`4`、ハイメモリ/多コア時は調整可） |
| **BLAS スレッド制御** | 並列実行時のスレッド爆発を防ぐため `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1` を既定設定可能にする | 同左（ワーカー数 × スレッド数が論理コア数を超えないよう制御） |
| **試行・時間制限** | CLI / 設定ファイルで `max_trials`（例: `20`）および `max_wall_time_sec`（例: `1800` 秒）を明示制御 | 1セッション上限 `max_wall_time_sec`（例: `10800`〜`28800` 秒）を設定し、チェックポイント経由で複数セッションに跨いで継続 |

### 2.2 ローカル負荷管理の制御機構
- **CLI および YAML 設定による強制上限**:
  - `--n-jobs`（デフォルト `1`、ローカルプロファイルでは `> 2` 指定時に注意ログを表示、明示フラグでのみ超過可）
  - `--max-trials`（最大マルチスタート試行回数）
  - `--max-wall-time`（秒単位の上限時間。各試行の開始前およびシーソー反復チェック時に経過時間を確認し、超過時は現在の状態を安全にチェックポイント保存してグレースフル終了）
  - `--blas-threads`（デフォルト `1`、子プロセス起動前に環境変数を設定）
- **シグナルハンドリング**: `SIGINT`（Ctrl+C）受信時に即座に異常終了せず、実行中のステップ完了または直近ベストを保存してから終了する。

### 2.3 ソルバー方針（`CLARABEL` / `MOSEK`）
- **標準ソルバー**: `CLARABEL`（オープンソース内点法ソルバー、`cvxpy` 標準対応）。**Phase 0 および Phase 1 の全機能は `CLARABEL` のみで完結して動作する**ことを必須要件とする。
- **任意ソルバー**: `MOSEK`（`MOSEKLM_LICENSE_FILE` 環境変数が設定され、かつ `mosek` パッケージが利用可能な場合に選択可能）。$d=4$ 以上の高次元 SDP や高精度クロスチェックで利用。
- **切替・比較設計**:
  - 統一ラッパー `SolverConfig` を通じて `solver: "CLARABEL" | "MOSEK"` を設定ファイルまたは CLI `--solver` で切替可能にする。
  - デフォルト精度設定（設定ファイルで上書き可能）：
    - `CLARABEL`: `tol_gap_abs=1e-9`, `tol_gap_rel=1e-9`, `tol_feas=1e-9`, `max_iter=500`
    - `MOSEK`: `MSK_DPAR_INTPNT_CO_TOL_PFEAS=1e-9`, `MSK_DPAR_INTPNT_CO_TOL_DFEAS=1e-9`, `MSK_DPAR_INTPNT_CO_TOL_REL_GAP=1e-9`
  - **比較モード（`compare-solvers` CLI コマンド）**: 同一の状態/測定インスタンスまたはチェックポイントに対し、`CLARABEL` と `MOSEK` の両方で状態 SDP / シーソー検証を実行し、生スコア・補正後の破れ・最小固有値・計算時間・ソルバーステータスの差分レポートを出力できる設計とする。
  - `MOSEK` 指定時にライセンスやパッケージが未導入の場合は、無断でフォールバックせず明確なエラーを返す（自動フォールバックは `--allow-solver-fallback` 指定時のみ許可し、実際に使用したソルバー名をログに必ず記録する）。

---

## 3. ディレクトリ構成

```text
c:\quantum-bell-explorer\
├── PLAN.md                              # 本設計書
├── phase1_reference.py                  # 【既存・変更禁止】Phase 1 参照データ (Pál–Vértesi 3x3 ansatz)
├── pyproject.toml                       # パッケージ定義・依存関係・pytest設定
├── README.md                            # セットアップ・CLI利用法・Colab手順概要
├── configs/                             # 実験・不等式定義設定（YAML）
│   ├── inequalities/
│   │   ├── chsh_2x2.yaml                # Phase 0: 2x2 CHSH
│   │   ├── asymmetric_smoke.yaml        # Phase 0: 非対称出力数（3値+2値）動作確認用
│   │   ├── pv_d3_ppt.yaml               # Phase 1: d=3 先行研究不等式 ([2,2,2] x [3,2])
│   │   └── pv_d4_ppt.yaml               # Phase 2: d=4 再現ベンチマーク ([2,2,2,2] x [4,2])
│   └── runs/
│       ├── phase0_local.yaml            # Phase 0 ローカル検証設定
│       ├── phase1_verify_local.yaml     # Phase 1 単体検証・摂動回復設定
│       ├── phase1_blind_local.yaml      # Phase 1 短時間ブラインド探索（ローカル用）
│       ├── phase2_d4_colab.yaml         # Phase 2 d=4 再現・探索（Colab用）
│       └── phase2_noise_colab.yaml      # Phase 2 白色ノイズ耐性解析用
├── src/
│   └── quantum_bell_explorer/
│       ├── __init__.py
│       ├── cli.py                       # CLI エントリポイント（verify / search / resume / compare-solvers / noise）
│       ├── config.py                    # 設定スキーマ（dataclass/pydantic）読込・バリデーション
│       ├── types.py                     # 状態・POVM・ベル不等式・結果オブジェクトの型定義
│       ├── inequalities.py              # 不等式ロード・ベル演算子構築・周辺確率展開
│       ├── sdp_core.py                  # cvxpy による状態SDP・アリス/ボブPOVM SDP・部分転置（SDP側）
│       ├── solvers.py                   # CLARABEL / MOSEK 統一ラッパー・オプション管理・比較実行
│       ├── seesaw.py                    # シーソー反復ループ・単調性監視・早期打ち切り・マルチスタート制御
│       ├── initializers.py              # 初期測定生成（Haarランダム射影・ランダムPOVM・参照測定摂動）
│       ├── validator.py                 # 独立バリデータ（古典上界総当たり・独立部分転置・補正後の破れ・上界ガード）
│       ├── noise.py                     # Phase 2 白色ノイズ耐性（臨界可視度算出・ノイズ探索補助）
│       ├── checkpoint.py                # チェックポイント保存/読込・アトミック書き込み・レジューム管理
│       ├── reporting.py                 # 検証/探索モード分離ログ・JSON/CSV/Markdown サマリ出力
│       └── references/
│           ├── __init__.py
│           └── phase1_adapter.py        # ルート直下の phase1_reference.py を importlib.util.spec_from_file_location 等でパス解決して安全にロードするアダプタ
├── notebooks/
│   └── colab_runner.ipynb               # Google Colab 実行用テンプレートノートブック
├── tests/
│   ├── test_partial_transpose.py        # 独立部分転置の必須テスト（2x3複素積/線形結合、d×d最大もつれ、補助Tiles UPB）
│   ├── test_validator.py                # 古典上界総当たり、補正後の破れ、PPT上界ガードのテスト
│   ├── test_sdp_core.py                 # 複素エルミート対応、可変出力数SDP、実対称モード分離のテスト
│   ├── test_seesaw_monotonicity.py      # 単調性検証・警告検知・チェックポイント/レジュームのテスト
│   ├── test_phase0.py                   # Phase 0 統合検証テスト（CHSH制約なし/PPT、非対称出力数）
│   └── test_phase1.py                   # Phase 1 統合検証テスト（単体SDP、摂動回復、モード分離ログ）
└── runs/                                # 実行出力先（.gitignore 対象）
    └── <run_id>/
        ├── config_snapshot.yaml
        ├── run_summary.json
        ├── trials.jsonl                 # 全試行の機械可読ログ（1試行1行）
        └── checkpoints/
            ├── state_latest.json        # レジューム用メタデータ（完了試行一覧、RNG情報、累積時間）
            ├── best_solution.npz        # ベスト解の複素配列（rho, A_povms, B_povms）
            ├── best_solution.json       # ベスト解の検証メトリクス・補正後の破れ・単調性ログ
            └── periodic/                # 一定試行ごとのスナップショット
```

---

## 4. 数学的要件と SDP・シーソー法設計

### 4.1 複素エルミート対応と実対称モードの分離
- **既定値（`matrix_field: "complex"`）**:
  - 密度行列 $\rho \in \mathbb{C}^{D \times D}$（$D = d_A d_B$）および POVM 要素 $A_{a|x} \in \mathbb{C}^{d_A \times d_A}$, $B_{b|y} \in \mathbb{C}^{d_B \times d_B}$ は、すべて複素エルミート行列（`np.complex128`、CVXPY では `cp.Variable((d, d), hermitian=True)`）として扱う。
  - 目的関数はエルミート作用素の内積として `cp.real(cp.trace(W @ X))` を用いる。また、実行時に虚部 $|\mathrm{Im}(\mathrm{Tr}(M \rho))| \le 10^{-10}$ を検証し、非エルミート汚染がないことを保証する。
- **実対称モード（`matrix_field: "real"`）**:
  - 明示的にオプション指定された場合のみ `np.float64` および `cp.Variable((d, d), symmetric=True)` を使用する。初期化器・SDP・バリデータの全層で `matrix_field` を明示的に引き渡し、暗黙の型変換を行わない。

### 4.2 可変出力数に対応するデータ構造
2値出力を前提とせず、設定ごとに異なる出力数を自然に扱えるデータモデルを採用する。

- **出力数仕様**:
  - `alice_outcomes: list[int]`（長さ $N_X$。各要素 $m_x \ge 2$ がアリスの設定 $x$ の出力数）
  - `bob_outcomes: list[int]`（長さ $N_Y$。各要素 $n_y \ge 2$ がボブの設定 $y$ の出力数）
  - 例（Phase 1）: `alice_outcomes = [2, 2, 2]`, `bob_outcomes = [3, 2]`
  - 例（Phase 2 d=4）: `alice_outcomes = [2, 2, 2, 2]`, `bob_outcomes = [4, 2]`
- **POVM 格納形式**:
  - `A_povms: list[list[np.ndarray]]`（`A_povms[x][a]` は $(d_A, d_A)$ 複素エルミート行列、$0 \le x < N_X, 0 \le a < m_x$）
  - `B_povms: list[list[np.ndarray]]`（`B_povms[y][b]` は $(d_B, d_B)$ 複素エルミート行列、$0 \le y < N_Y, 0 \le b < n_y$）
- **ベル不等式の統一表現**:
  - 一般の二部ベル汎関数を確率項の線形結合として定義する：
    $$I(p) = c_0 + \sum_{(a,b,x,y) \in \mathcal{T}} c_{a,b,x,y}\, p(a,b \mid x,y) \le L$$
  - スパース項リスト `terms: list[BellTerm]`（各要素は `{coeff: float, a: int, b: int, x: int, y: int}`）として保持する。
  - インデックス範囲検証（$0 \le x < N_X$, $0 \le a < m_x$, $0 \le y < N_Y$, $0 \le b < n_y$）を設定読込時に厳格に行う。
  - CHSH のような相関表記（$E_{xy} = \sum_{a,b} (-1)^{a+b} p(ab|xy)$）も同一の `terms` 形式で表現する（設定ファイル上で明示展開、またはロード時展開）。

### 4.3 各 SDP サブ問題の定式化
1 回のシーソー反復は、以下の 3 つの凸最適化（SDP）サブステップで構成する。

#### ステップ 1: 状態最適化 SDP（$\{A_{a|x}\}, \{B_{b|y}\}$ 固定）
ベル演算子 $M = c_0 I_{D} + \sum_{(a,b,x,y)} c_{a,b,x,y} (A_{a|x} \otimes B_{b|y})$ を構築し、以下を解く：

$$
\begin{aligned}
\max_{\rho}\quad & \mathrm{Re}\,\mathrm{Tr}(M \rho) \\
\text{s.t.}\quad & \rho \succeq 0, \quad \mathrm{Tr}(\rho) = 1, \\
& \rho^{T_B} \succeq 0 \quad (\text{`ppt_constraint = True` の場合のみ})
\end{aligned}
$$

- CVXPY での部分転置 $\rho^{T_B}$ は、複素行列に対しても共役を取らない**単純部分転置**となるよう、行列要素インデックスの再配置（線形アフィン式）で明示的に構成し、単体テストで `validator` の独立部分転置実装と完全一致することを検証する。

#### ステップ 2: アリス測定最適化 SDP（$\rho, \{B_{b|y}\}$ 固定）
ボブの測定を縮約した有効作用素（部分トレース）を各 $(x, a)$ ごとに構築する：

$$W_{a|x} = \mathrm{Tr}_B\!\left[\left(I_A \otimes \sum_{b,y} c_{a,b,x,y} B_{b|y}\right)\rho\right] \in \mathbb{C}^{d_A \times d_A}$$

部分トレースの巡回性より $W_{a|x}$ はエルミート行列であり、目的関数は設定 $x$ ごとに完全に分離する。したがって各 $x \in \{0, \dots, N_X - 1\}$ に対して独立に以下の小規模 SDP を解く（高速化かつ高数値精度）：

$$
\begin{aligned}
\max_{\{A_{a|x}\}_{a=0}^{m_x-1}}\quad & \sum_{a=0}^{m_x-1} \mathrm{Re}\,\mathrm{Tr}(W_{a|x} A_{a|x}) \\
\text{s.t.}\quad & A_{a|x} \succeq 0 \quad (\forall a = 0, \dots, m_x - 1), \\
& \sum_{a=0}^{m_x-1} A_{a|x} = I_{d_A}
\end{aligned}
$$

#### ステップ 3: ボブ測定最適化 SDP（$\rho, \{A_{a|x}\}$ 固定）
同様にアリス側を部分トレースして有効作用素を構築する：

$$V_{b|y} = \mathrm{Tr}_A\!\left[\left(\sum_{a,x} c_{a,b,x,y} A_{a|x} \otimes I_B\right)\rho\right] \in \mathbb{C}^{d_B \times d_B}$$

各 $y \in \{0, \dots, N_Y - 1\}$ に対して独立に以下を解く：

$$
\begin{aligned}
\max_{\{B_{b|y}\}_{b=0}^{n_y-1}}\quad & \sum_{b=0}^{n_y-1} \mathrm{Re}\,\mathrm{Tr}(V_{b|y} B_{b|y}) \\
\text{s.t.}\quad & B_{b|y} \succeq 0 \quad (\forall b = 0, \dots, n_y - 1), \\
& \sum_{b=0}^{n_y-1} B_{b|y} = I_{d_B}
\end{aligned}
$$

### 4.4 シーソー単調性の検証と異常検知
理想的な厳密解では、状態更新・アリス更新・ボブ更新のどのサブステップでもベルスコアは単調非減少（$S_k \ge S_{k-1}$）である。本設計では以下を全試行で常時実行する：

1. 各サブステップ $k$ の直後に、直近の変数 $(\rho, A, B)$ から直接評価した生ベルスコア $S_k$ と差分 $\Delta S_k = S_k - S_{k-1}$ を記録する。
2. **判定基準**:
   - $\Delta S_k \ge -10^{-7}$: 正常（$[-10^{-7}, 0)$ は浮動小数点丸め・内点法許容誤差内の微小揺らぎとして記録）。
   - $\Delta S_k < -10^{-7}$: **単調性異常（`MONOTONICITY_WARNING`）**を発行し、該当イテレーション・サブステップ種別・ソルバーステータス・降下幅を記録する。
   - 設定 `strict_monotonicity_abort: true` の場合、または大幅な降下（例：$\Delta S_k < -10^{-4}$）やソルバー失敗（`INFEASIBLE`, `SOLVER_ERROR`）が発生した場合は当該試行を異常終了（`status = "numerical_error"`）としてマークし、次試行へ進む。
3. 各試行のサマリに `monotonicity_violations_count` および `max_score_drop` を必須項目として記録する。

### 4.5 初期測定生成（初期化戦略）
検証モードとブラインド探索モードに応じて以下を提供する：
- `reference_exact`: [phase1_reference.py](file:///c:/quantum-bell-explorer/phase1_reference.py) の測定をそのまま使用（Phase 1 単体検証用）。
- `reference_perturbed`: 参照測定に対し、各設定ごとにランダムなユニタリ変換 $U_x(\epsilon) = \exp(i \epsilon H_x)$（エルミート行列 $H_x$、強度 $\epsilon$）による回転および/または最大混合 POVM $\frac{I}{m_x}$ との混合 $(1-\eta)A_{a|x} + \eta \frac{I}{m_x}$ を施し、初期スコアが意図的に低下していることを確認してからシーソー法を開始（Phase 1 動的検証用）。
- `random_projective`: 各設定につき Haar ランダムユニタリ行列 $U \in U(d)$（実対称モード時は $O(d)$）を生成し、列ベクトルによるランク 1 射影を $m_x$ グループに分配して射影測定を構成（$m_x > d$ の場合は不足分をゼロ行列またはランダム POVM にフォールバック）。
- `random_povm`: 各出力 $a$ に複素（または実）ガウス行列 $G_a$ から $E_a = G_a^\dagger G_a \succ 0$ を作り、総和 $S = \sum_a E_a$ を用いて $A_{a|x} = S^{-1/2} E_a S^{-1/2}$ により一般 POVM を生成。
- `mixed`: 試行ごとに `random_projective` と `random_povm` を指定比率で混在（ブラインド探索での局所解脱出性向上のため）。

---

## 5. 厳密バリデータ（`validator.py`）の仕様

`validator.py` は `sdp_core.py` の内部実装に一切依存せず、純粋な NumPy / SciPy 演算のみで独立に結果を検証するモジュールとする。

### 5.1 局所上界（古典上界）の独立再計算
- 設定ファイルに記載された `classical_bound` をそのまま信用せず、探索開始前および結果検証時に必ず独立再計算する。
- **アルゴリズム**:
  - アリスの決定論的戦略 $\vec{a} \in \prod_{x=0}^{N_X-1} \{0, \dots, m_x - 1\}$ とボブの決定論的戦略 $\vec{b} \in \prod_{y=0}^{N_Y-1} \{0, \dots, n_y - 1\}$ の全組み合わせを総当たり（直積列挙）し、
    $$L_{\text{calc}} = c_0 + \max_{\vec{a},\, \vec{b}} \sum_{(a,b,x,y) \in \mathcal{T}} c_{a,b,x,y}\, \delta_{a, a_x}\, \delta_{b, b_y}$$
    を計算する。
  - 計算量目安：
    - Phase 0 CHSH: $2^2 \times 2^2 = 16$ 通り
    - Phase 1 ($d=3$): $2^3 \times (3 \cdot 2) = 48$ 通り
    - Phase 2 ($d=4$): $2^4 \times (4 \cdot 2) = 128$ 通り
  - **一致検証**: $|L_{\text{calc}} - L_{\text{config}}| \le 10^{-12}$ を確認する。不一致の場合は即座に `ClassicalBoundMismatchError` を送出して実行を停止する。
  - 将来的に戦略総数が $10^7$ を超える大規模設定が投入された場合は、計算時間爆発を防ぐため上限エラーを出し、暗黙スキップを行わない。

### 5.2 独立した部分転置実装と必須テスト仕様
- **独立実装**:
  - `sdp_core.py`（CVXPY のアフィンインデックス変換）とは独立に、`validator.py` 内で $d_A \times d_A$ 個の各 $d_B \times d_B$ 部分ブロックに対して単純転置（`block.T`、共役転置 `.conj().T` ではない）を適用する明示的ブロックアルゴリズムを実装する：
    $$(X^{T_B})_{i d_B + k,\, j d_B + l} = X_{i d_B + l,\, j d_B + k}$$
- **必須単体テスト（`tests/test_partial_transpose.py`）**:
  1. **【主テスト 1】$2 \times 3$ 複素ランダム行列の積・線形結合テスト**:
     - $A_k \in \mathbb{C}^{2 \times 2}, B_k \in \mathbb{C}^{3 \times 3}$ および複素係数 $\gamma_k \in \mathbb{C}$ をランダム生成（非零の虚部を含む）。
     - 単積 $(A \otimes B)^{T_B} = A \otimes B^T$ および線形結合 $\left(\sum_k \gamma_k A_k \otimes B_k\right)^{T_B} = \sum_k \gamma_k (A_k \otimes B_k^T)$ を全要素について `atol=1e-13` で検証する。
     - 併せて $(A \otimes B)^{T_B} \neq A \otimes B^\dagger$（共役転置と明確に異なること）をアサーションし、複素転置の取り違えバグを確実に防ぐ。
  2. **【主テスト 2】$d \times d$ 最大もつれ状態の固有値テスト**:
     - $d \in \{2, 3, 4\}$ について最大もつれ状態 $|\Phi_d^+\rangle = \frac{1}{\sqrt{d}}\sum_{i=0}^{d-1} |i, i\rangle$ の密度行列 $\rho_{\Phi} = |\Phi_d^+\rangle\langle\Phi_d^+|$ を構成する。
     - $\rho_{\Phi}^{T_B}$ の最小固有値が厳密に $-1/d$（許容誤差 `1e-13`）であることを検証する（さらに負固有値 $-1/d$ の重複度が $d(d-1)/2$、正固有値 $+1/d$ の重複度が $d(d+1)/2$ であることも確認）。
  3. **【補助テスト】Tiles UPB 状態テスト**:
     - $3 \times 3$ の Tiles UPB（Unextendible Product Basis）直交補空間状態 $\rho_{\text{Tiles}} = \frac{1}{4}(I_9 - \sum_{j=0}^{4} |\psi_j\rangle\langle\psi_j|)$ を構成し、$\lambda_{\min}(\rho_{\text{Tiles}}) \ge -10^{-13}$ かつ $\lambda_{\min}(\rho_{\text{Tiles}}^{T_B}) \ge -10^{-13}$（PPT）であることを補助テストとして確認する。
  4. **整合性テスト**: `sdp_core.py` の部分転置演算子と `validator.py` の独立部分転置の出力が、ランダム複素エルミート行列上で `atol=1e-13` 以内で一致することを確認する。

### 5.3 「補正後の破れ（Repaired Violation）」の算出アルゴリズム
内点法ソルバーの数値出力には通常 $10^{-9}$〜$10^{-11}$ 程度の微小な負固有値や完備性誤差が混入する。これを物理的に有効な状態・POVM に補正したうえで再評価した値を**「補正後の破れ（Repaired Violation）」**として記録する。

#### (1) 状態の補正（PSD と PPT の同時修復）
1. エルミート化: $\tilde{\rho} = \frac{1}{2}(\rho + \rho^\dagger)$。生の非エルミート誤差 $\|\rho - \rho^\dagger\|_F$ と生トレース誤差 $|\mathrm{Tr}(\tilde{\rho}) - 1|$ を記録する。
2. トレース正規化: $\hat{\rho} = \tilde{\rho} / \mathrm{Tr}(\tilde{\rho})$。
3. 最小固有値計算:
   - $\lambda_{\text{raw}} = \lambda_{\min}(\hat{\rho})$
   - `ppt_constraint = True` の場合は独立部分転置を用いて $\lambda_{\text{pt}} = \lambda_{\min}(\hat{\rho}^{T_B})$ を算出し、$\lambda_{\text{worst}} = \min(\lambda_{\text{raw}}, \lambda_{\text{pt}})$ とする（非 PPT モード時は $\lambda_{\text{worst}} = \lambda_{\text{raw}}$）。
4. 最大混合状態 $\frac{I_D}{D}$（$D = d_A d_B$）との微小混合:
   $$\rho_{\text{repaired}} = (1 - \alpha)\hat{\rho} + \alpha \frac{I_D}{D}$$
   - $\lambda_{\text{worst}} \ge 0$ なら $\alpha = 0$。
   - $\lambda_{\text{worst}} < 0$ なら、$(1 - \alpha)\lambda_{\text{worst}} + \frac{\alpha}{D} \ge 0$ を満たす下限値
     $$\alpha_0 = \frac{-\lambda_{\text{worst}}}{\frac{1}{D} - \lambda_{\text{worst}}}$$
     を算出する。浮動小数点丸めにより $\rho_{\text{repaired}}$ または $\rho_{\text{repaired}}^{T_B}$ の最小固有値が負に残らないよう、初期値 $\alpha = \min(1.0,\, \alpha_0 + 10^{-14})$ から開始し、実測の最小固有値が $\ge 0$ になるまで必要に応じて $\alpha$ を微小増分（最大数回の反復）して確定する。
   - $\left(\frac{I_D}{D}\right)^{T_B} = \frac{I_D}{D}$ であるため、この単一の $\alpha$ によって**PSD と PPT を同時に満たす**。

#### (2) POVM の補正（一様シフト正規化）
アリスの各設定 $x$（出力数 $m_x$）およびボブの各設定 $y$（出力数 $n_y$）について独立に以下を適用する（以下アリス側で記述、ボブ側も同一）：
1. エルミート化: $\tilde{A}_{a|x} = \frac{1}{2}(A_{a|x} + A_{a|x}^\dagger)$。生の完備性誤差 $e_{\text{comp}, x} = \left\|\sum_{a=0}^{m_x-1} \tilde{A}_{a|x} - I_{d_A}\right\|_F$ を記録する。
2. 完備性の等配分調整（数値残差の吸収）:
   $$\hat{A}_{a|x} = \tilde{A}_{a|x} - \frac{1}{m_x}\left(\sum_{a'=0}^{m_x-1} \tilde{A}_{a'|x} - I_{d_A}\right)$$
   これによりエルミート性を保ったまま $\sum_{a=0}^{m_x-1} \hat{A}_{a|x} = I_{d_A}$ が機械精度で成立する。
3. 最小固有値計算: $\mu_x = \min_{a \in \{0, \dots, m_x-1\}} \lambda_{\min}(\hat{A}_{a|x})$。
4. 一様シフト正規化:
   - $\mu_x \ge 0$ なら $\delta_x = 0$。
   - $\mu_x < 0$ なら $\delta_x = -\mu_x$（浮動小数点丸め対策の微小マージンを加算し、全 $a$ で実測 $\lambda_{\min}(A'_{a|x}) \ge 0$ を確認）として、
     $$A'_{a|x} = \frac{\hat{A}_{a|x} + \delta_x I_{d_A}}{1 + m_x \delta_x}$$
   - これにより全 $a$ で $A'_{a|x} \succeq 0$ かつ $\sum_{a=0}^{m_x-1} A'_{a|x} = I_{d_A}$ が同時に成立する。

#### (3) 再計算と品質警告
- 補正済み $(\rho_{\text{repaired}}, A', B')$ から直接確率 $p'(a,b|x,y) = \mathrm{Re}\,\mathrm{Tr}\!\left[(A'_{a|x} \otimes B'_{b|y})\rho_{\text{repaired}}\right]$ を計算し、
  - `repaired_score` $= I(p')$
  - `repaired_violation` $= I(p') - L_{\text{calc}}$
  を算出する（生の値 `raw_score`, `raw_violation` も併記）。
- 補正量が過大（例: $\alpha > 10^{-5}$ または $\max(\delta_x, \delta_y) > 10^{-5}$ または生完備性誤差 $> 10^{-5}$）な場合は、`REPAIR_LARGE_WARNING` を記録し、ソルバー収束不良として監視する。

### 5.4 不等式固有の PPT 最大破れ上界ガード
- 不等式定義に任意フィールド `known_ppt_max_violation: Optional[float]` と `max_violation_tol: float`（既定 `1.0e-6`）を設ける。これはベルスコア `score` そのものではなく、**破れ幅 `violation = score - classical_bound` の上界**を表す。
- **発火条件（AND 条件）**:
  1. 実行設定が PPT 制約ありモード（`ppt_constraint: true`）であること。
  2. 該当不等式に `known_ppt_max_violation` が `null` 以外で設定されていること。
  3. `raw_violation > known_ppt_max_violation + max_violation_tol` または `repaired_violation > known_ppt_max_violation + max_violation_tol` であること。
- 発火時は `PPT_MAX_VIOLATION_EXCEEDED` 警告をログおよび検証レポートに記録する（バグ・部分転置ミス・ソルバー数値破綻の早期発見装置として機能する）。PPT 制約なしモードや `known_ppt_max_violation: null` の場合は一切発火しない。

---

## 6. 設定ファイルスキーマ

設定は**「不等式定義（`configs/inequalities/*.yaml`）」**と**「実行条件（`configs/runs/*.yaml`）」**に分離し、再利用性と再現性を高める。

### 6.1 不等式定義スキーマ（例: `configs/inequalities/pv_d3_ppt.yaml`）

```yaml
name: pv_d3_ppt
description: "Pal-Vertesi (2017, arXiv:1704.08600) 3x3 PPT Bell inequality"
alice_outcomes: [2, 2, 2]
bob_outcomes: [3, 2]
classical_bound: 0.0
constant_offset: 0.0
# 不等式固有の任意設定（score ではなく破れ幅 violation = score - classical_bound の上界。PPT制約モード時のみ上界ガードとして機能）
known_ppt_max_violation: 4.8012e-4
max_violation_tol: 1.0e-6
# 項定義: sum(coeff * p(a, b | x, y)) <= classical_bound
terms:
  - { coeff:  1.0, a: 0, b: 0, x: 0, y: 1 }  # +p(00|01)
  - { coeff: -1.0, a: 0, b: 0, x: 0, y: 0 }  # -p(00|00)
  - { coeff: -1.0, a: 0, b: 1, x: 1, y: 0 }  # -p(01|10)
  - { coeff: -1.0, a: 0, b: 2, x: 2, y: 0 }  # -p(02|20)
  - { coeff: -1.0, a: 1, b: 0, x: 1, y: 1 }  # -p(10|11)
  - { coeff: -1.0, a: 1, b: 0, x: 2, y: 1 }  # -p(10|21)
```

> **Phase 2 $d=4$ 不等式 (`configs/inequalities/pv_d4_ppt.yaml`) の項定義**:
> `alice_outcomes: [2, 2, 2, 2]`, `bob_outcomes: [4, 2]`, `classical_bound: 0.0`, `known_ppt_max_violation: null`（既知上界の確定値が設定されるまでは `null`）とし、以下の11項を定義する：
> `+2 p(00|01) - 2 p(00|00) - p(02|10) - p(03|10) - p(10|11) - p(01|20) - p(03|20) - p(10|21) - p(01|30) - p(02|30) - p(10|31) <= 0`

### 6.2 実行設定スキーマ（例: `configs/runs/phase1_blind_local.yaml`）

```yaml
run_name: phase1_blind_local
run_mode: blind_search        # "verify_ref" | "verify_perturbed" | "blind_search" | "noise_analysis"
inequality_config: configs/inequalities/pv_d3_ppt.yaml

system:
  dim_a: 3
  dim_b: 3
  ppt_constraint: true
  matrix_field: complex       # "complex" (既定) | "real" (明示オプション)

solver:
  name: CLARABEL              # "CLARABEL" | "MOSEK"
  allow_fallback: false
  options:
    tol_gap_abs: 1.0e-9
    tol_gap_rel: 1.0e-9
    tol_feas: 1.0e-9
    max_iter: 500

seesaw:
  init_strategy: mixed        # "reference_exact" | "reference_perturbed" | "random_projective" | "random_povm" | "mixed"
  projective_ratio: 0.7       # mixed時の射影初期値割合
  perturbation:               # verify_perturbed モード時のみ使用
    unitary_strength: 0.06
    depolarizing_weight: 0.01
    require_initial_drop_below: 1.5e-4
  max_iters: 200
  patience_iters: 12          # 連続停滞ステップ数による早期打ち切り
  tol_improve: 1.0e-9
  monotonicity_tol: 1.0e-7    # 許容誤差 -1e-7 を超える降下で警告
  strict_monotonicity_abort: false

search:
  seed: 20260101
  max_trials: 30
  max_wall_time_sec: 1800     # ローカル負荷制御: 30分上限
  stop_on_target_violation: null
  n_jobs: 1                   # ローカルPC既定 1（推奨上限 2）
  blas_threads: 1

checkpoint:
  output_dir: runs/
  save_every_trials: 5
  save_every_sec: 300
  keep_periodic_snapshots: 5
```

---

## 7. チェックポイント・レジューム・ログ設計

### 7.1 検証モードと探索モードの厳格な分離
すべての出力ファイル（`run_summary.json`, `trials.jsonl`, `best_solution.json`）に `run_mode` を必須メタデータとして埋め込み、以下を明確に区別する：
- `verify_ref`: 参照測定からの単体状態 SDP 検証
- `verify_perturbed`: 摂動を加えた参照測定からのシーソー回復検証
- `blind_search`: ランダム初期値からの完全ブラインド探索
- `noise_analysis`: 発見済み・再現済み解に対する白色ノイズ耐性解析

### 7.2 チェックポイント保存仕様
- **保存タイミング**:
  1. `repaired_violation` のベスト更新時（即時保存）
  2. 一定試行数完了ごと（`save_every_trials`）
  3. 一定時間経過ごと（`save_every_sec`）
  4. `max_wall_time_sec` 到達時または `SIGINT` 受信時のグレースフル終了時
- **保存内容**:
  - `best_solution.npz`: `rho`（生）, `rho_repaired`, `A_povms`（フラット化＋出力数配列で可変出力を完全復元）, `B_povms`, `A_repaired`, `B_repaired`（複素 `complex128` そのまま保持）
  - `best_solution.json`: `run_mode`, `trial_id`, `trial_seed`, `solver_name`, `raw_score`, `raw_violation`, `repaired_score`, `repaired_violation`, `classical_bound_verified`, 固有値ログ（`lambda_min_rho_raw`, `lambda_min_rho_pt_raw`, `lambda_min_rho_repaired`, `lambda_min_rho_pt_repaired`）, 補正パラメータ（`alpha`, `delta_a`, `delta_b`）, 単調性ログ（`monotonicity_violations_count`, `max_score_drop`, スコア推移配列）, 警告フラグ一覧, ランク参考値（特異値しきい値 $10^{-6}$ での `rho` ランク・`rho_pt` ランク）
  - `state_latest.json`: 完了済み `trial_id` リスト、ルート `seed`、累積経過時間、ベスト試行 ID、設定ハッシュ
- **アトミック書き込み**: 一時ファイル（`*.tmp`）へ書き出した後に `os.replace()` で置換し、Colab 強制切断やローカル中断時のファイル破損を防ぐ。

### 7.3 決定論的シード管理とレジューム手順
- 各試行 $k \in \{0, \dots, \text{max\_trials}-1\}$ のシードは、ルートシードから `np.random.SeedSequence(root_seed).spawn(max_trials)[k]` により決定論的に導出する。
- これにより、`n_jobs=1` でも `n_jobs=4` でも、また途中再開（`--resume runs/<run_id>`）した場合でも、**未実行の `trial_id` に対して同一の乱数系列で再開可能**となる。
- レジューム時は `config_snapshot.yaml` の不等式・次元・モードの整合性を検証し、不一致があればエラーで防止する。

---

## 8. 段階的な検証・探索フェーズ設計

### 8.1 Phase 0（基盤テスト・ローカル）
すべての基礎数理・SDP・バリデータ・単調性チェックの健全性を短時間で検証する。

| 検証項目 | 設定条件 | 合格基準 |
| :--- | :--- | :--- |
| **0-1. 制約なし 2×2 CHSH** | $d_A=d_B=2$, 出力 `[2,2]` × `[2,2]`, 古典上界 `2.0`, `ppt_constraint=false`, `CLARABEL` | 生スコアおよび補正後スコアが $2\sqrt{2} \approx 2.82842712$ と誤差 **`1e-5` 以内**。単調性異常 0 件。 |
| **0-2. PPT 制約あり 2×2 CHSH** | $d_A=d_B=2$, 出力 `[2,2]` × `[2,2]`, 古典上界 `2.0`, `ppt_constraint=true`, 複数ランダム初期値（例: 10試行） | 全試行で生スコア・補正後スコアともに **`2.0 + 1e-6` 以下**、かつ $\lambda_{\min}(\rho) \ge -10^{-7}$、$\lambda_{\min}(\rho^{T_B}) \ge -10^{-7}$。 |
| **0-3. 非対称出力数の小規模動作確認** | 3値＋2値混在（例: アリス `[2,2,2]` × ボブ `[3,2]` または `[3,2]` × `[3,2]`、$d_A=d_B=2$ および $3$、複素エルミート、短反復） | 可変出力数の POVM 変数構築・部分トレース・古典上界総当たり・一様シフト補正・チェックポイント保存/読込がエラーなく完了し、単調性チェックを通過。 |

### 8.2 Phase 1（$d=3$ 先行研究再現・ローカル可）
- **対象不等式**: Pál–Vértesi (2017) 3×3 PPT ベル不等式
  - 出力数: アリス `[2, 2, 2]`、ボブ `[3, 2]`
  - 式: $p(00|01) - p(00|00) - p(01|10) - p(02|20) - p(10|11) - p(10|21) \le 0$
  - 古典上界: `0`（全 48 戦略の総当たりで自動検証）
  - PPT 最大破れ上界ガード: `known_ppt_max_violation = 4.8012e-4`
- **参照データ**: プロジェクト直下の [phase1_reference.py](file:///c:/quantum-bell-explorer/phase1_reference.py) の `get_measurements(t)` および `find_reference_solution()` のみを使用。`src/quantum_bell_explorer/references/phase1_adapter.py` はカレントディレクトリや `sys.path` に依存せず、プロジェクトルート直下の `phase1_reference.py` の絶対パスを解決したうえで `importlib.util.spec_from_file_location` と `importlib.util.module_from_spec` を用いて安全に動的ロードする。
- **使用ソルバー**: `CLARABEL` のみで全合格条件を満たすこと（`MOSEK` は任意の比較検証用）。

| モード | 検証・探索内容 | 合格条件 / 扱い |
| :--- | :--- | :--- |
| **1-1. 単体検証 (`verify_ref`)** | `find_reference_solution()` から得たパラメータ `t`（および `get_measurements(t)`）の測定を固定し、本プロジェクトの `sdp_core`（複素エルミート + PPT 制約 + `CLARABEL`）で状態 SDP を解き、`validator` で評価 | **必須合格**: 補正後の破れが **`2.65e-4` 以上**（論文値約 $2.65264 \times 10^{-4}$）、かつ PPT 最大破れ上界ガード未超過。 |
| **1-2. 動的検証 (`verify_perturbed`)** | 参照測定に意図的な摂動（ランダムユニタリ回転＋微小ノイズ混合、既定 `unitary_strength=0.06, depolarizing_weight=0.01`）を加え、初期測定での状態 SDP による破れ幅が参照値より明確に低下（例: $\le 1.5 \times 10^{-4}$）することを確認したうえで、シーソー法全体（状態・アリス・ボブ反復）を実行 | **必須合格**: 単調非減少（$\Delta S \ge -10^{-7}$）を保ちつつ収束し、再び補正後の破れ **`2.65e-4` 以上**へ回復すること。 |
| **1-3. ブラインド探索 (`blind_search`)** | 参照測定を一切使わず、ランダム初期 POVM（複素エルミート）からのマルチスタート探索を実行 | **必須要件**: `verify_ref` / `verify_perturbed` とログ上で明確に区別された独立モードとして正常動作すること。探索により得られた解のランク（低ランク再現等）は参考ログに留め、必須合格条件にはしない。 |

### 8.3 Phase 2（ベル非局所性に限定した拡張・本番探索）
Phase 2 は Google Colab（通常 CPU、`CLARABEL` または `MOSEK`）での長時間実行を主想定とし、**標準的な二部ベル非局所性の範囲内に限定**する。

#### 2A. $d=4$ 再現ベンチマーク
- **対象不等式**:
  - 次元: $d_A = 4, d_B = 4$（密度行列 $16 \times 16$、複素エルミート）
  - 出力数: アリス `[2, 2, 2, 2]`、ボブ `[4, 2]`
  - 式:
    $$2p(00|01) - 2p(00|00) - p(02|10) - p(03|10) - p(10|11) - p(01|20) - p(03|20) - p(10|21) - p(01|30) - p(02|30) - p(10|31) \le 0$$
  - 古典上界: `0`（全 128 戦略の総当たりで自動検証）
  - 目標値: 約 **$2.10913 \times 10^{-4}$**
- **探索戦略**:
  - ランダム初期値（射影中心の `mixed` 戦略）からの大規模マルチスタート探索。
  - 上位候補解に対して、微小摂動リスタート（Local Basin Polish）および高精度トレランス再最適化（`CLARABEL` / 利用可能なら `MOSEK` クロスチェック）を適用。

#### 2B. 拡張探索（ベル非局所性に限定）
1. **白色ノイズ耐性解析（臨界可視度 $v_c$ の評価・改善探索）**:
   - 白色ノイズ混合状態 $\rho(v) = v \rho_{\text{repaired}} + (1 - v) \frac{I_D}{D}$ に対し、最大混合状態での期待値 $S_{\text{white}} = I\!\left(p\left(\frac{I_D}{D}, A', B'\right)\right)$ と補正後スコア $S_{\text{repaired}}$ から臨界可視度
     $$v_c = \frac{L_{\text{calc}} - S_{\text{white}}}{S_{\text{repaired}} - S_{\text{white}}}$$
     および最大白色ノイズ耐性 $p_{\text{noise}} = 1 - v_c$ を算出する（$S_{\text{repaired}} > L_{\text{calc}} > S_{\text{white}}$ の場合）。
   - さらに、固定された不等式の下で白色ノイズ耐性比の改善を目指し、現在の臨界可視度 $v_k \in (0, 1)$ に対する Dinkelbach 補助目的関数
     $$\max_{\rho, A, B}\; \big[v_k S(\rho, A, B) + (1 - v_k) S_{\text{white}}(A, B) - L_{\text{calc}}\big]$$
     の最大化によるシーソー拡張も Phase 2 の解析モジュール `noise.py` に組み込む（実装上はアリス・ボブ更新に有効状態 $\rho_{\text{eff}}(v_k) = v_k \rho + (1 - v_k) \frac{I_D}{D}$ を渡し、状態更新は $v_k > 0$ より通常のベル演算子最大化と等価となる）。
2. **別設定・別不等式での PPT 破れ探索**:
   - 設定ファイル追加のみで投入可能なベル不等式（例: 既存の $d=3, 4$ 向け一般化 Vértesi–Brunner / Pál–Vértesi 型不等式や設定数・出力数の拡張）を対象に、同一パイプラインでブラインド探索を行う。

#### 2C. Phase 2 の成功指標と打ち切り条件（数値案）

| 探索タスク | 成功指標（目標ライン） | 1試行あたりの打ち切り条件 | キャンペーン全体の打ち切り条件 |
| :--- | :--- | :--- | :--- |
| **d=4 再現ベンチマーク** | ・**目標**: `repaired_violation >= 2.10e-4`（最低合格ライン: `>= 2.00e-4`）<br>・補正量 $\alpha \le 10^{-6}$, $\max\delta \le 10^{-6}$<br>・単調性異常 0 件 | ・`max_iters = 300`<br>・停滞打ち切り: 連続 `patience_iters = 15` 反復で $\Delta S < 10^{-9}$<br>・任意枝刈り: `iter = 30` 時点で $S < -5 \times 10^{-3}$ かつ直近 5 反復の改善 $< 10^{-6}$ | ・1 Colab セッションあたり `max_trials = 300` または `max_wall_time_sec = 14400`（4時間）<br>・累積 `max_trials = 1500` で総括判断<br>・目標 `2.105e-4` 到達時は高精度精査フェーズへ移行 |
| **白色ノイズ耐性解析** | ・Phase 1 ($d=3$) および Phase 2 ($d=4$) 再現解の $v_c$ をベースラインとして確定<br>・改善マイルストーン: $p_{\text{noise}} = 1 - v_c$ がベースライン比 **+5% 以上改善**、または新規不等式で $v_c < 0.999$（$p_{\text{noise}} > 10^{-3}$） | ・Dinkelbach 外側反復 `max_outer_iters = 10`（$|\Delta v_c| < 10^{-6}$ で収束）<br>・内側シーソー `max_iters = 200`, `patience_iters = 12` | ・`max_trials = 200` / セッション<br>・`max_wall_time_sec = 14400`（4時間）<br>・直近 100 試行で最良 $v_c$ の改善幅 $< 10^{-5}$ なら打ち切り |
| **別設定・別不等式 PPT 破れ探索** | ・**有意な破れ検出**: `repaired_violation >= 1.0e-5`<br>・補正耐性: `repaired_violation >= 10 * abs(raw_violation - repaired_violation)` かつ $\alpha \le 10^{-7}$<br>・可能なら `CLARABEL` / `MOSEK` 両方で一致確認 | ・`max_iters = 250`<br>・停滞打ち切り: `patience_iters = 15`, `tol_improve = 1e-9` | ・初期スクリーニング: 不等式あたり `max_trials = 200`, `max_wall_time_sec = 7200`（2時間）<br>・スクリーニングで `repaired_violation > 1e-6` の兆候が出た不等式のみ本番 `max_trials = 1000` へ昇格、未検出なら打ち切り |

---

## 9. テスト計画

`pytest` を用い、ローカル環境（`CLARABEL` のみ・`n_jobs=1`）で完結する自動テストスイートを整備する。

| テストファイル | 対象・検証内容 | 必須性 / 実行時間目安 |
| :--- | :--- | :--- |
| `tests/test_partial_transpose.py` | 1. $2 \times 3$ 複素ランダム行列の積・線形結合で $(A \otimes B)^{T_B} = A \otimes B^T$（共役転置ではないこと含む）を要素単位検証<br>2. $d \in \{2, 3, 4\}$ 最大もつれ状態の最小固有値が $-1/d$ であることを検証<br>3. （補助）Tiles UPB 状態の PSD / PPT 検証<br>4. `sdp_core` 部分転置と `validator` 独立部分転置の一致検証 | **必須** / `< 1 秒` |
| `tests/test_validator.py` | ・CHSH / Phase 1 / Phase 2 各不等式の古典上界総当たり一致＆意図的な誤設定値での例外送出<br>・負固有値を含む状態・POVM に対する補正アルゴリズムの PSD/PPT/完備性回復と `repaired_violation` 計算<br>・PPT 上界ガード（PPT 有効＋設定ありのみ警告、PPT 無効または `null` では非発火） | **必須** / `< 2 秒` |
| `tests/test_sdp_core.py` | ・複素エルミート変数（非零虚部を含むベル演算子）での最適解検証<br>・実対称モード（`matrix_field: "real"`）との分離動作確認<br>・可変出力数（`[2,2,2]` × `[3,2]`、`[4,2]` 等）での部分トレースと POVM SDP 最適化の整合性 | **必須** / `< 5 秒` |
| `tests/test_seesaw_monotonicity.py` | ・シーソー各サブステップの単調非減少ログ記録<br>・意図的にスコアを低下させるモックで `MONOTONICITY_WARNING` が `-1e-7` 境界で正しく発火すること<br>・チェックポイントのアトミック保存と `--resume` による決定論的再開（全試行連続実行と途中再開結果の一致） | **必須** / `< 5 秒` |
| `tests/test_phase0.py` | ・制約なし 2×2 CHSH: $|S - 2\sqrt{2}| \le 10^{-5}$<br>・PPT 制約あり 2×2 CHSH: 全試行 $\le 2.0 + 10^{-6}$、$\lambda_{\min}(\rho), \lambda_{\min}(\rho^{T_B}) \ge -10^{-7}$<br>・非対称出力数（3値＋2値混在）での小規模シーソー完走 | **必須** / `< 15 秒` |
| `tests/test_phase1.py` | ・`phase1_reference.py` 参照測定での単体 SDP 検証（補正後の破れ $\ge 2.65 \times 10^{-4}$）<br>・摂動初期測定からの動的シーソー回復検証（低下確認 → 補正後の破れ $\ge 2.65 \times 10^{-4}$ 回復）<br>・ブラインド探索モード（小試行数スモーク）の独立動作と `run_mode` 分離ログ確認 | **必須** / `30〜90 秒`（`@pytest.mark.slow` 分離可） |

---

## 10. Google Colab 運用手順

長時間の大量マルチスタートや Phase 2 本番探索では Google Colab（通常 CPU ランタイム）を使用する。Colab のランタイムは一定時間でリセットされるため、**コード受け渡し**と**チェックポイント永続化**を明確に分離して運用する。

### 10.1 コード受け渡し方式

#### 方式 A（推奨）: Git リポジトリ経由の `git clone` ＋ チェックポイントのみ Google Drive 保存
再現性・バージョン管理（どのコミットハッシュで発見した解かの追跡）に優れるため、こちらを第一推奨とする。

1. **ローカル PC でコードと設定をコミット＆プッシュ**（`runs/` などの大容量出力は `.gitignore` で除外、`phase1_reference.py` はリポジトリに含める）。
2. **Colab セル 1（Google Drive マウント）**:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```
3. **Colab セル 2（リポジトリ取得・インストール）**:
   ```bash
   git clone https://github.com/<your-account>/quantum-bell-explorer.git /content/quantum-bell-explorer
   # 既にクローン済みなら: git -C /content/quantum-bell-explorer pull
   pip install -e /content/quantum-bell-explorer
   ```
4. **Colab セル 3（チェックポイント出力先を Google Drive に指定して実行）**:
   ```bash
   python -m quantum_bell_explorer.cli search \
     --config /content/quantum-bell-explorer/configs/runs/phase2_d4_colab.yaml \
     --output-dir /content/drive/MyDrive/quantum_bell_runs/phase2_d4_exp01 \
     --n-jobs 2 \
     --max-wall-time 14400
   ```
5. **セッション切断後の途中再開（レジューム）**:
   新しい Colab ランタイムでセル 1・2 を再実行した後、同一の Drive 出力先を指定して `--resume` を実行する：
   ```bash
   python -m quantum_bell_explorer.cli resume \
     --checkpoint-dir /content/drive/MyDrive/quantum_bell_runs/phase2_d4_exp01 \
     --max-wall-time 14400
   ```

#### 方式 B（代替）: Google Drive 同期フォルダからの直接実行
Git リポジトリを用意しない個人検証や素早い試行錯誤向け。

1. ローカル PC の Google Drive 同期フォルダ（例: `MyDrive/quantum-bell-explorer/`）へプロジェクトを同期する。
2. Colab で Drive をマウントし、`pip install -e /content/drive/MyDrive/quantum-bell-explorer` を実行する。
3. 探索実行時は、I/O 遅延を避けるためコード参照はそのままでも、一時ファイルや頻繁なログ書き込みは `/content/work_runs/` に行い、チェックポイント確定時のみ Drive へコピー（またはチェックポイント間隔を `save_every_trials: 10` 以上に設定）する。

### 10.2 Colab での `MOSEK` 利用手順（任意）
- `MOSEK` を使用する場合は、ライセンスファイル `mosek.lic` を公開 Git リポジトリには**絶対に含めず**、個人の Google Drive の非公開パス（例: `/content/drive/MyDrive/secrets/mosek.lic`）に配置する。
- Colab セル上で以下を設定して実行する：
  ```bash
  pip install mosek
  export MOSEKLM_LICENSE_FILE=/content/drive/MyDrive/secrets/mosek.lic
  python -m quantum_bell_explorer.cli compare-solvers \
    --checkpoint /content/drive/MyDrive/quantum_bell_runs/phase2_d4_exp01/checkpoints/best_solution.npz \
    --config /content/quantum-bell-explorer/configs/runs/phase2_d4_colab.yaml
  ```

---

## 11. 実装ロードマップ（次工程）

本設計書の承認後、以下の順序で段階的に実装・テストを進める。

1. **Step 1（土台・型・設定・独立バリデータ）**:
   - `pyproject.toml`, `types.py`, `config.py`, `inequalities.py`, `validator.py` を実装。
   - `tests/test_partial_transpose.py`（2×3 複素積/線形結合、$d \times d$ 最大もつれ、補助 Tiles UPB）および `tests/test_validator.py` を先行パスさせる。
2. **Step 2（SDP コア・ソルバーラッパー・シーソー・チェックポイント）**:
   - `solvers.py`, `sdp_core.py`, `initializers.py`, `seesaw.py`, `checkpoint.py`, `reporting.py` を実装。
   - `tests/test_sdp_core.py`, `tests/test_seesaw_monotonicity.py` をパスさせる。
3. **Step 3（Phase 0 完了）**:
   - Phase 0 用設定ファイルおよび `tests/test_phase0.py` を実装し、ローカル環境（`CLARABEL`）で全合格条件を達成。
4. **Step 4（Phase 1 完了）**:
   - `references/phase1_adapter.py`、Phase 1 用設定、CLI (`cli.py`)、および `tests/test_phase1.py` を実装し、単体検証・摂動回復検証・ブラインド探索モードの分離動作をローカルで確認。
5. **Step 5（Phase 2 準備・Colab テンプレート）**:
   - `noise.py`、Phase 2 ($d=4$・白色ノイズ耐性) 設定ファイル、および `notebooks/colab_runner.ipynb` を整備し、ローカルでのスモークテスト確認後に Colab 本番探索へ移行する。
