

# DEFINE — Lab 2: Single-Agent Reinforcement Learning

## 1. Project Name

**Reinforcement Learning: FrozenLake with Q-Learning & SARSA**

## 2. Problem Definition

### 2.1. Problem Statement

Xây dựng hệ thống Reinforcement Learning sử dụng môi trường FrozenLake 4×4 của Gymnasium, trong đó một Agent học cách di chuyển từ START đến GOAL mà không rơi vào các ô HOLE.

Project triển khai và so sánh hai thuật toán:
- Q-Learning (Off-policy Temporal Difference Learning).
- SARSA (On-policy Temporal Difference Learning).

Môi trường được thử nghiệm ở hai chế độ:

- `is_slippery=False`: Môi trường Deterministic, sử dụng làm Baseline để kiểm tra hoạt động cơ bản của các thuật toán.
- `is_slippery=True`: Môi trường Stochastic, là thiết lập thực nghiệm chính để đánh giá và so sánh Q-Learning với SARSA.

### 2.2. Project Objectives

1. Hiểu và triển khai thuật toán Q-Learning và SARSA.
2. Hiểu sự khác biệt giữa On-policy và Off-policy Learning.
3. Xây dựng và sử dụng Q-table để lưu trữ giá trị hành động.
4. Hiểu cơ chế Temporal Difference Learning và cách cập nhật Q-value.
5. Đánh giá và so sánh hiệu quả của Q-Learning và SARSA trong môi trường Stochastic.
6. Tạo nền tảng kiến thức cho việc tìm hiểu Deep Q-Network (DQN).

## 3. Target Users

### 3.1. Students
- Tìm hiểu nguyên lý hoạt động của Q-Learning và SARSA.
- Thực hành triển khai Reinforcement Learning thông qua FrozenLake.
- Quan sát quá trình Agent học và cập nhật Q-table.

### 3.2. Instructors
- Đánh giá tính chính xác của thuật toán.
- Kiểm tra quy trình triển khai và thực nghiệm.
- Đánh giá kết quả và khả năng giải thích của người thực hiện.

### 3.3. Report Readers
- Tìm hiểu các khái niệm và cơ chế của hai thuật toán.
- Quan sát quá trình học thông qua mô phỏng và biểu đồ tương tác.
- So sánh kết quả thực nghiệm giữa Q-Learning và SARSA.

## 4. Input & Output

### 4.1. Input

**Environment Configuration**

| Parameter | Description | Value |
|---|---|---|
| Environment | Reinforcement Learning environment | FrozenLake 4×4 |
| State Space | Số lượng trạng thái | 16 (0–15) |
| Action Space | Số lượng hành động | 4 |
| Reward | Cơ chế phần thưởng | Gymnasium default reward |
| is_slippery | Chế độ chuyển trạng thái | True / False |

**Training Configuration**

| Parameter | Description |
|---|---|
| Algorithm | Q-Learning hoặc SARSA |
| alpha | Learning Rate |
| gamma | Discount Factor |
| epsilon | Initial Exploration Rate |
| epsilon_decay | Exploration decay rate |
| episodes | Number of Training Episodes |
| seed | Random Seed |

Các tham số Training Configuration phải có thể cấu hình để phục vụ thực nghiệm.

### 4.2. Output

**A. Python Training Results**

- Trained Q-table.
- Reward per episode.
- Training statistics.
- Learning curves.
- Kết quả và thông tin quá trình Training.

**B. Python Evaluation Results**

- Success Rate.
- Average Steps per Successful Episode.
- Kết quả đánh giá với `epsilon=0`.
- Kết quả so sánh Q-Learning và SARSA.
- Kết quả tổng hợp qua nhiều Random Seeds.

**C. Interactive HTML Report**

Một file duy nhất có tên `report.html`, bao gồm:

- Nội dung giải thích và phân tích các Phase.
- Hình ảnh minh họa và sơ đồ thuật toán.
- Bảng kết quả thực nghiệm.
- Biểu đồ Learning Curves và Training Statistics.
- Q-table visualization.
- Interactive FrozenLake simulation.
- Mô phỏng Training Q-Learning và SARSA trực tiếp trên trình duyệt.

Toàn bộ CSS và JavaScript được nhúng trực tiếp trong file HTML. Các tài nguyên hình ảnh cần thiết cũng phải được tích hợp để báo cáo hoạt động độc lập.

**D. JavaScript Interactive Module**

JavaScript phải triển khai Q-Learning và SARSA thực sự, không sử dụng mô hình mô phỏng đơn giản hóa.

Các chức năng:
- Hỗ trợ `is_slippery=True` và `False`.
- Cấu hình alpha, gamma, epsilon, epsilon decay và số lượng episodes.
- Training Q-Learning và SARSA.
- Hiển thị Q-table và cập nhật Q-value trong quá trình Training.
- Hiển thị Learning Curves và Training Statistics.
- Hỗ trợ hai chế độ tương tác:
  1. Fast Training: chạy nhanh quá trình Training.
  2. Step-by-step Simulation: quan sát từng bước di chuyển của Agent trên bản đồ FrozenLake, State, Action, Reward và Q-values tương ứng.

**Phân biệt nguồn kết quả:**

- Python là nguồn kết quả thực nghiệm chính thức, được sử dụng trong báo cáo và đánh giá Success Criteria.
- JavaScript phục vụ mô phỏng, tương tác và học tập; kết quả JavaScript không thay thế kết quả thực nghiệm chính thức từ Python.

## 5. Core Features

### M01 — Environment Setup

- Khởi tạo môi trường FrozenLake 4×4 bằng Gymnasium.
- Cấu hình `is_slippery=True` và `False`.
- Xác định State Space, Action Space và Reward.
- Kiểm tra khả năng tương tác giữa Agent và Environment.

### M02 — Q-Learning Implementation

- Triển khai thuật toán Q-Learning.
- Khởi tạo và quản lý Q-table.
- Sử dụng Epsilon-Greedy để lựa chọn Action.
- Cập nhật Q-value theo công thức Q-Learning.
- Kiểm tra tính chính xác của thuật toán.

### M03 — SARSA Implementation

- Triển khai thuật toán SARSA.
- Sử dụng Epsilon-Greedy để lựa chọn Action.
- Cập nhật Q-value theo công thức SARSA.
- Kiểm tra tính chính xác của thuật toán.

### M04 — Training

- Thực hiện Training cho cả Q-Learning và SARSA.
- Hỗ trợ cấu hình Training Parameters.
- Ghi nhận Reward và Training Statistics.
- Lưu Q-table sau Training.
- Theo dõi quá trình học thông qua Learning Curves.
- Hỗ trợ nhiều Random Seeds để đánh giá tính ổn định.

### M05 — Evaluation & Comparison

- Đánh giá Agent sau Training với `epsilon=0`.
- Tính Success Rate.
- Tính Average Steps per Successful Episode.
- Tổng hợp kết quả qua nhiều Random Seeds.
- So sánh Q-Learning và SARSA.
- Trực quan hóa và phân tích kết quả thực nghiệm.

## 6. Technology Constraints

### 6.1. Backend / Experiment

- **Language:** Python.
- **Environment:** Gymnasium — FrozenLake.
- **Numerical Computation:** NumPy.
- Python chịu trách nhiệm triển khai thuật toán, Training, Evaluation và tạo dữ liệu thực nghiệm chính thức.

### 6.2. Frontend / Interactive Report

- **HTML:** Cấu trúc báo cáo.
- **CSS:** Thiết kế và bố cục.
- **JavaScript:** Interactive Simulation và triển khai Q-Learning, SARSA trên trình duyệt.

### 6.3. Implementation Constraints

1. Q-Learning và SARSA phải được triển khai đúng công thức cập nhật Q-value.
2. JavaScript phải sử dụng cùng cơ chế Environment FrozenLake 4×4 như Python, bao gồm cả hai chế độ `is_slippery`.
3. JavaScript phải thực hiện Training trực tiếp trên trình duyệt, không gọi Python Backend.
4. Python là nguồn dữ liệu thực nghiệm chính thức.
5. JavaScript Simulation chỉ phục vụ mục đích tương tác và trực quan hóa.
6. Kết quả thực nghiệm phải được lưu trữ và sử dụng nhất quán trong quá trình phân tích.
7. Báo cáo phải là một file `report.html`, nhúng toàn bộ CSS và JavaScript.
8. Ngôn ngữ báo cáo là tiếng Việt, giữ nguyên các thuật ngữ chuyên ngành tiếng Anh.
9. Giao diện sử dụng Light Mode, tối ưu cho Desktop/Laptop.
10. Phong cách thiết kế Editorial + Technical, kết hợp hình ảnh minh họa, sơ đồ kỹ thuật, bảng dữ liệu và biểu đồ.

## 7. Evaluation — Success Criteria

### 7.1. Functional Criteria

- Công thức cập nhật của cả Q-Learning và SARSA phải chính xác khi kiểm tra bằng các ví dụ tính tay.
- Training và Evaluation (`epsilon=0`) phải chạy hoàn chỉnh với cả `is_slippery=True` và `False`.
- Cùng Random Seed và cùng cấu hình phải cho kết quả Python có thể tái lập.
- JavaScript Module phải vượt qua kiểm tra đối chiếu tính chính xác của công thức cập nhật với Python.

### 7.2. Experimental Criteria

**Experimental Setup**

- Sử dụng 10 Random Seeds.
- Đánh giá riêng Q-Learning và SARSA.
- Thực hiện Evaluation với `epsilon=0`.

**A. Deterministic Environment — `is_slippery=False`**

- Cả hai thuật toán phải đạt GOAL trong ít nhất 9/10 Random Seeds.
- Đường đi tối ưu từ START đến GOAL có độ dài 6 steps.

**B. Stochastic Environment — `is_slippery=True`**

- Mỗi Random Seed phải có ít nhất 1.000 Evaluation Episodes cho mỗi thuật toán.
- Tính Success Rate riêng cho từng Random Seed.
- Tính trung bình Success Rate của 10 Random Seeds.
- Success Rate trung bình phải đạt ít nhất 60%.

Công thức:

\[
SuccessRate_{mean}
=
\frac{1}{10}
\sum_{i=1}^{10} SuccessRate_i
\]

**C. Learning Performance**

- Learning Curve thể hiện quá trình cải thiện và dần ổn định của Agent.
- Có đủ dữ liệu để phân tích và so sánh hai thuật toán, kể cả khi không xuất hiện sự khác biệt rõ ràng.
- Không bắt buộc Q-table phải hội tụ tuyệt đối trong Stochastic Environment, vì Constant Learning Rate có thể khiến Q-values tiếp tục dao động.

### 7.3. Deliverable Criteria

- Hoàn thành triển khai Q-Learning và SARSA.
- Có kết quả Training và Evaluation từ Python.
- Có biểu đồ so sánh giữa hai thuật toán.
- Phân tích ảnh hưởng của Epsilon Decay.
- Giải thích đặc tính an toàn (Safety Characteristics) của SARSA so với Q-Learning trong môi trường Stochastic.
- Trả lời đầy đủ 5 câu hỏi trong yêu cầu bài thực hành.
- Báo cáo có bảng dữ liệu, biểu đồ và nội dung phân tích thực nghiệm.
- Mỗi Phase phải có phần đối chiếu Results với Success Criteria tương ứng.
- Hoàn thành file `report.html` với các chức năng tương tác đã xác định.

## 8. Report Structure

Báo cáo được tổ chức thành nhiều trang nội dung trong cùng một file HTML.

### 8.1. Overall Structure

1. Overview
2. Phase 1 — Environment Setup
3. Phase 2 — Q-Learning Implementation
4. Phase 3 — SARSA Implementation
5. Phase 4 — Training
6. Phase 5 — Evaluation & Comparison
7. Conclusion

### 8.2. Navigation

- Sidebar nằm bên trái.
- Nội dung chính nằm bên phải.
- Có Previous và Next ở cuối mỗi trang.
- Overview không có Previous.
- Conclusion không có Next.

### 8.3. Standard Phase Sections

Mỗi Phase từ Phase 1 đến Phase 5 có bốn phần nội dung tiêu chuẩn:

**1. Ý tưởng (Concept)**

- Mô tả nhiệm vụ của Phase.
- Giải thích cơ chế xử lý.
- Trình bày công thức toán học nếu có.

**2. Trực quan và kết quả (Visualization & Results)**

- Hình ảnh minh họa.
- Sơ đồ hoặc Interactive Simulation.
- Biểu đồ và bảng kết quả thực nghiệm tương ứng.

**3. Input và Output**

- Input nhận từ Module hoặc Phase trước.
- Output tạo ra từ Phase hiện tại.
- Mối liên hệ giữa Output hiện tại và Input của Module hoặc Phase tiếp theo.

**4. Source Code minh họa**

- Trình bày các đoạn Python Code cốt lõi.
- Tập trung vào logic quan trọng của Phase.
- Không yêu cầu đưa toàn bộ Source Code vào báo cáo.

Có thể bổ sung các phần khác nếu cần thiết để giải thích đầy đủ nội dung của Phase. Không bắt buộc phải tạo biểu đồ hoặc dữ liệu không phù hợp với nội dung thực tế.

### 8.4. Phase Evaluation

Mỗi Phase phải có phần đối chiếu giữa Results và Success Criteria tương ứng, nhằm xác định mức độ hoàn thành và phát hiện các vấn đề còn tồn tại.

## 9. Final Deliverables

1. Source Code Python triển khai Environment, Q-Learning, SARSA, Training và Evaluation.
2. Kết quả thực nghiệm chính thức từ Python.
3. Các biểu đồ và dữ liệu phục vụ phân tích.
4. Một file `report.html` chứa toàn bộ báo cáo, giao diện và chức năng tương tác.
5. Báo cáo phân tích và so sánh Q-Learning với SARSA trên FrozenLake 4×4.

