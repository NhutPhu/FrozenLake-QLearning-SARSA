# DESIGN.md: FrozenLake with Q-Learning & SARSA

## 1. Kiến trúc hệ thống

### 1.1. Tổng quan

Dự án giải bài toán điều khiển rời rạc `FrozenLake-v1` (bản đồ 4x4) của Gymnasium bằng hai thuật toán Temporal Difference Learning không mô hình (Model-free RL): Q-Learning (Off-policy) và SARSA (On-policy). Hệ thống gồm 5 module độc lập (M01 đến M05), dùng chung cấu hình thực nghiệm trong `src/config.py` và điều phối qua `run_pipeline.py`.

```text
M01: FrozenLakeEnv (Gymnasium 4x4 wrapper + EnvInfo, is_slippery True/False)
        |
        v
     QTable (q_table.py) + BaseAgent (base_agent.py, Epsilon-Greedy)
        |
        +----------------------------------+
        v                                  v
M02: QLearningAgent (Off-policy TD)   M03: SARSAAgent (On-policy TD)
        |                                  |
        +----------------+-----------------+
                         v
M04: Trainer (Huấn luyện đa seed -> TrainResult, lưu Q-table .npz)
                         |
                         v
M05: PolicyEvaluator (Đánh giá epsilon=0 -> EvalResult, so sánh 10 seeds)
                         |
                         v
     Report Generator -> results/report.html (HTML/CSS/JS độc lập)
```

M01 được truyền vào M04 để huấn luyện và vào M05 để đánh giá chính sách tham lam (`epsilon=0`). Python tạo toàn bộ dữ liệu thực nghiệm chính thức (Q-table, Learning Curves, bảng so sánh 10 seeds). File `results/report.html` nhúng dữ liệu thực nghiệm từ Python cùng module JavaScript độc lập triển khai lại môi trường FrozenLake 4x4, Q-Learning và SARSA để người đọc mô phỏng trực tiếp trên trình duyệt.

### 1.2. Nguyên tắc tổ chức và quy tắc viết code

- Toàn bộ logic thuật toán và thực nghiệm nằm trong `src/`, tổ chức theo class và dataclass với đầu vào, đầu ra rõ ràng.
- Viết code ngắn gọn nhất có thể, chỉ làm đúng yêu cầu của module; không thêm wrapper, helper hay lớp trừu tượng chưa cần dùng.
- Tin tưởng hợp đồng kiểu dữ liệu giữa các module nội bộ: module trước đã chuẩn hóa đầu ra (ví dụ M01 trả sẵn `int`, `float`, `bool`) thì module sau (M02 đến M05) không kiểm tra lại tính hợp lệ của đầu vào, chỉ kiểm tra tối thiểu ở ranh giới cấu hình bên ngoài nếu thật sự cần.
- File `run_pipeline.py` điều phối toàn bộ luồng M01 đến M05 cho cả hai chế độ `is_slippery=False` (Baseline) và `is_slippery=True` (Stochastic), lưu Q-table vào `models/`, xuất dữ liệu thực nghiệm JSON vào `results/` và vẽ biểu đồ vào `results/figures/`.
- File `results/report.html` là báo cáo đơn file (nhúng toàn bộ CSS, JavaScript và bộ ảnh minh họa từ `images/` cùng biểu đồ từ `results/figures/`), giao diện Light Mode tối ưu cho Desktop/Laptop theo phong cách Editorial + Technical, chia 7 trang (Overview, Phase 1 đến Phase 5, Conclusion) với thanh điều hướng bên trái và nút Previous/Next ở cuối trang.
- Kết quả Python và mô phỏng JavaScript tách biệt rõ nguồn: Python cung cấp số liệu chính thức để đối chiếu Success Criteria; JavaScript chỉ phục vụ mô phỏng tương tác và trực quan hóa.

## 2. Cấu trúc thư mục

```text
Lab 2 - Q Leanring/
├── DEFINE.md                                # Định nghĩa bài toán và tiêu chí đánh giá
├── DESIGN.md                                # Kiến trúc hệ thống và giao diện module
├── README.md                                # Hướng dẫn cài đặt và chạy
├── requirements.txt                         # Thư viện Python cần thiết (gymnasium, numpy, matplotlib, pytest)
├── pytest.ini                               # Cấu hình pythonpath và testpaths cho pytest
├── run_pipeline.py                          # Điều phối luồng M01 -> M05, lưu model, xuất JSON và biểu đồ
├── models/                                  # Q-table đã huấn luyện (.npz) của M04 theo chế độ, thuật toán và seed
├── src/
│   ├── config.py                            # Cấu hình môi trường và siêu tham số huấn luyện/đánh giá
│   ├── environment/
│   │   └── frozen_lake.py                   # M01: FrozenLakeEnv, EnvInfo
│   ├── agents/
│   │   ├── q_table.py                       # QTable: lưu trữ, truy xuất, greedy policy và lưu/nạp .npz
│   │   ├── base_agent.py                    # BaseAgent: lớp cơ sở dùng QTable và Epsilon-Greedy
│   │   ├── q_learning.py                    # M02: QLearningAgent (kế thừa BaseAgent)
│   │   └── sarsa.py                         # M03: SARSAAgent (kế thừa BaseAgent)
│   ├── training/
│   │   └── trainer.py                       # M04: TrainResult, Trainer
│   └── evaluation/
│       └── evaluator.py                     # M05: EvalResult, ComparisonSummary, PolicyEvaluator
├── images/                                  # Bộ ảnh minh họa tạo bằng AI cho báo cáo HTML
├── results/
│   ├── experiment_results.json              # Kết quả thực nghiệm chính thức (10 seeds, 2 chế độ, 2 thuật toán)
│   ├── report.html                          # Báo cáo tương tác đơn file (nhúng CSS, JS, hình ảnh)
│   └── figures/                             # Biểu đồ Learning Curves, so sánh Success Rate, phân tích Epsilon Decay
└── tests/
    └── test_pipeline.py                     # Kiểm thử công thức tính tay, tái lập seed và luồng M01 -> M05
```

## 3. Cấu hình thực nghiệm mặc định (`src/config.py`)

Hai thiết lập môi trường mặc định trong `ENV_CONFIGS`:

| Chế độ | `map_name` | `is_slippery` | `train_episodes` | `eval_episodes` | `alpha` | `gamma` | `epsilon_start` | `epsilon_min` | `epsilon_decay` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Deterministic (Baseline) | `4x4` | `False` | 2,000 | 100 | 0.1 | 0.99 | 1.0 | 0.01 | 0.995 |
| Stochastic (Chính) | `4x4` | `True` | 15,000 | 1,000 | 0.1 | 0.99 | 1.0 | 0.01 | 0.9995 |

Các tham số và quy ước dùng chung:
- `ENV_ID = "FrozenLake-v1"`, `N_STATES = 16`, `N_ACTIONS = 4` (0: Left, 1: Down, 2: Right, 3: Up).
- `SEEDS = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]` (10 `experiment_seed` cố định). Từ mỗi `experiment_seed`, hàm `derive_seeds(experiment_seed) -> SeedBundle` (dùng `np.random.SeedSequence`) sinh 3 seed độc lập cho `agent_seed`, `train_env_seed` và `eval_env_seed`.
- Cấu hình phân cấp bằng dataclass: `ExperimentConfig` chứa 4 config con gồm `EnvConfig` (`map_name`, `is_slippery`), `AgentConfig` (`algorithm`, `alpha`, `gamma`), `TrainConfig` (`episodes`, `epsilon_start`, `epsilon_min`, `epsilon_decay`) và `EvalConfig` (`num_episodes`), kèm `experiment_seed`. `ENV_CONFIGS` lưu sẵn 2 `ExperimentConfig` cho `"deterministic"` và `"stochastic"` (ghi đè tham số khi cần bằng `dataclasses.replace`).
- Thí nghiệm khảo sát Epsilon Decay: chạy trên cả 2 thuật toán (`q_learning`, `sarsa`), chỉ ở chế độ `is_slippery=True`, với 3 mức `EPSILON_DECAY_SWEEP = [0.995, 0.999, 0.9995]` trên toàn bộ 10 `SEEDS`.
- Learning Curve: tính trung bình trượt (moving average) theo cửa sổ cố định trên từng seed trước, sau đó tổng hợp `mean +/- std` qua 10 seeds để vẽ biểu đồ.

## 4. Chi tiết giao diện các module

### M01: `src/environment/frozen_lake.py`

- Dataclass `EnvInfo`: lưu `env_id`, `map_name`, `is_slippery`, `n_states`, `n_actions`, `action_meanings`, `grid_desc` (bản đồ 4x4 gồm `S`, `F`, `H`, `G`), `max_steps`.
- Class `FrozenLakeEnv(is_slippery=True, map_name="4x4", render_mode=None)`: bao bọc `gymnasium.make("FrozenLake-v1", ...)`, cung cấp `from_config(config, render_mode=None)`, `reset(seed=None) -> tuple[int, dict]`, `step(action) -> tuple[int, float, bool, bool, dict]`, `sample_action()`, `classify_outcome(reward, terminated, truncated)`, `info() -> EnvInfo`, `close()` và context manager (`with`).

### Thành phần dùng chung cho Agent: `src/agents/q_table.py` và `src/agents/base_agent.py`

- Class `QTable(n_states=16, n_actions=4)` (trong `q_table.py`):
  - Quản lý mảng NumPy `values` kích thước `(n_states, n_actions)` khởi tạo bằng 0.
  - Cung cấp các phương thức `get(state, action) -> float`, `set(state, action, value)`, `max_value(state) -> float`, `best_action(state, rng=None) -> int` (phá hòa ngẫu nhiên nếu truyền `rng`, chọn chỉ số nhỏ nhất nếu `rng=None`), `greedy_policy() -> np.ndarray`, `save(path)` và `load(path)` định dạng `.npz`.
- Class `BaseAgent(n_states=16, n_actions=4, alpha=0.1, gamma=0.99, seed=None)` (trong `base_agent.py`):
  - Khởi tạo `self.q_table = QTable(n_states, n_actions)` và bộ sinh số ngẫu nhiên `self.rng = np.random.default_rng(seed)` (nhận `agent_seed` sinh từ `experiment_seed`).
  - Cung cấp `select_action(state, epsilon, deterministic=False) -> int` theo chiến lược Epsilon-Greedy. Phá hòa tách riêng bằng cờ `deterministic`: khi `deterministic=False` (kể cả lúc huấn luyện với `epsilon=0`) vẫn phá hòa ngẫu nhiên qua `self.rng`; khi `deterministic=True` (lúc đánh giá) luôn chọn hành động tham lam xác định (chỉ số nhỏ nhất khi hòa).
  - Cung cấp `save(path)` và `load(path)` ủy quyền trực tiếp cho `self.q_table`.

### M02: `src/agents/q_learning.py`

- Class `QLearningAgent(BaseAgent)`: kế thừa toàn bộ khởi tạo, `q_table`, `select_action`, `save`, `load` từ `BaseAgent`.
- Phương thức `update(state, action, reward, next_state, terminated) -> float`: cập nhật Off-policy theo công thức `Q(s, a) <- Q(s, a) + alpha * (r + gamma * max_a' Q(s', a') * (1 - terminated) - Q(s, a))` thông qua `self.q_table` và trả về TD error. Khi `terminated=True` (rơi xuống HOLE hoặc đến GOAL) thì ngắt bootstrap (`target = r`); khi `truncated=True` (hết bước tối đa) vẫn giữ bootstrap.

### M03: `src/agents/sarsa.py`

- Class `SARSAAgent(BaseAgent)`: kế thừa toàn bộ khởi tạo, `q_table`, `select_action`, `save`, `load` từ `BaseAgent`.
- Phương thức `update(state, action, reward, next_state, next_action, terminated) -> float`: cập nhật On-policy theo công thức `Q(s, a) <- Q(s, a) + alpha * (r + gamma * Q(s', a') * (1 - terminated) - Q(s, a))` thông qua `self.q_table` với `next_action` được chọn sẵn từ chính sách Epsilon-Greedy hiện tại, và trả về TD error. Khi `terminated=True` thì ngắt bootstrap (`target = r`); khi `truncated=True` vẫn giữ bootstrap.

### M04: `src/training/trainer.py`

- Nhận `ExperimentConfig` (chứa `EnvConfig`, `AgentConfig`, `TrainConfig`, `EvalConfig` và `experiment_seed`), dùng `derive_seeds(experiment_seed)` để cấp `agent_seed` cho Agent và `train_env_seed` cho môi trường huấn luyện.
- Dataclass `TrainResult`: lưu `config`, `q_table`, `episode_rewards` (`np.ndarray`), `episode_steps` (`np.ndarray`), `episode_outcomes` (danh sách/mảng gồm `"goal"`, `"hole"`, `"timeout"`), `epsilon_history` (`np.ndarray`), `execution_time`.
- Class `Trainer(env, config)`: thực thi vòng lặp huấn luyện tương ứng với Q-Learning (chọn `a` mỗi bước với `deterministic=False`, cập nhật bằng `max Q(s', .)`) hoặc SARSA (chọn `a` ban đầu và chọn `a'` trước khi cập nhật mỗi bước với `deterministic=False`), ghi nhận kết cục từng episode (`goal`, `hole`, `timeout`), giảm `epsilon = max(epsilon_min, epsilon * epsilon_decay)` sau mỗi episode, lưu `q_table` ra `models/` khi được yêu cầu.

### M05: `src/evaluation/evaluator.py` và `run_pipeline.py`

- Dataclass `EvalResult`: lưu `algorithm`, `is_slippery`, `experiment_seed`, `num_episodes`, `success_rate`, `hole_rate`, `timeout_rate`, `avg_steps_success` (trung bình số bước trên các episode đạt GOAL), `episode_rewards`, `episode_steps`, `episode_outcomes` (`"goal"`, `"hole"`, `"timeout"`).
- Dataclass `ComparisonSummary`: tổng hợp kết quả 10 seeds cho từng thuật toán và từng chế độ, gồm `mean_success_rate`, `std_success_rate`, `min_success_rate`, `hole_rate` (trung bình 10 seeds), `timeout_rate` (trung bình 10 seeds), `seeds_reaching_goal`, `mean_avg_steps_success` và danh sách `per_seed_results`.
- Class `PolicyEvaluator(env, num_episodes=1000, eval_env_seed=None)`: nhận `eval_env_seed` sinh từ `experiment_seed`, chạy đánh giá thuần tham lam (`epsilon=0`, `deterministic=True`) trên `q_table` đã huấn luyện, tính `success_rate`, `hole_rate`, `timeout_rate` và `avg_steps_success`.
- Class `ExperimentPipeline` (trong `run_pipeline.py`): chạy đầy đủ 10 seeds x 2 chế độ x 2 thuật toán, chạy thí nghiệm Epsilon Decay (2 thuật toán x `is_slippery=True` x 3 mức decay x 10 seeds), tính Learning Curve (trung bình trượt từng seed rồi tổng hợp `mean +/- std`), đối chiếu trực tiếp với các ngưỡng trong `DEFINE.md` (ít nhất 9/10 seeds đạt GOAL với 6 bước ở `is_slippery=False`; `mean_success_rate >= 60%` với 1,000 episodes/seed ở `is_slippery=True`), xuất `results/experiment_results.json` và sinh biểu đồ vào `results/figures/`.

### Báo cáo tương tác: `results/report.html`

- Tổ chức 7 trang trong một file HTML duy nhất: Overview, Phase 1 (Environment Setup), Phase 2 (Q-Learning Implementation), Phase 3 (SARSA Implementation), Phase 4 (Training), Phase 5 (Evaluation & Comparison), Conclusion.
- Bố cục gồm Sidebar bên trái để chuyển trang, vùng nội dung chính bên phải, và nút Previous/Next ở cuối trang (Overview không có Previous, Conclusion không có Next).
- Mỗi Phase từ 1 đến 5 gồm 4 phần chuẩn (Ý tưởng, Trực quan và kết quả, Input và Output, Source Code minh họa) kèm mục đối chiếu Results với Success Criteria.
- Module JavaScript nhúng sẵn gồm `FrozenLakeJS` (mô phỏng đúng bản đồ 4x4 và xác suất trượt 1/3 cho hướng định đi và hai hướng vuông góc khi `is_slippery=True`), `QLearningJS` và `SARSAJS`, hỗ trợ chỉnh `is_slippery`, `alpha`, `gamma`, `epsilon`, `epsilon_decay`, `episodes` và 2 chế độ: Fast Training và Step-by-step Simulation (hiển thị bản đồ, State, Action, Reward, Q-table và Learning Curve cập nhật trực tiếp).

## 5. Quy ước luồng dữ liệu và kiểm thử

- Dữ liệu giữa các module Python trong cùng tiến trình truyền trực tiếp qua dataclass (`EnvInfo`, `ExperimentConfig`, `TrainResult`, `EvalResult`, `ComparisonSummary`).
- Dữ liệu lưu trữ lâu dài dùng `.npz` nén cho `q_table` trong `models/` và `.json` cho toàn bộ số liệu thực nghiệm trong `results/experiment_results.json`.
- Bộ kiểm thử tự động `tests/test_pipeline.py` xác minh:
  - Khởi tạo và tương tác M01 ở cả `is_slippery=False` và `is_slippery=True`.
  - Công thức cập nhật Q-Learning và SARSA khớp với giá trị tính tay (bao gồm trường hợp `terminated=True` ngắt bootstrap và `terminated=False` giữ bootstrap).
  - Tính tái lập (reproducibility): cùng `experiment_seed` và cùng `ExperimentConfig` cho ra cùng `q_table` và `episode_rewards`.
  - Lưu/nạp `q_table` định dạng `.npz` không sai lệch.
  - Đánh giá M05 với `epsilon=0` đạt đường đi tối ưu 6 bước trên môi trường `is_slippery=False`.
  - Đối chiếu công thức cập nhật của module JavaScript trong `report.html` khớp với Python trên cùng chuỗi transition mẫu.
