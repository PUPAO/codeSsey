import time
import numpy as np

# ==========================================
# 1. 배열 만들기와 shape 읽기 (전역 변수)
# ==========================================
theta = np.linspace(0.0, 2.0 * np.pi, 100)
grid_x, grid_y = np.meshgrid(np.arange(5), np.arange(3))

rng = np.random.default_rng(42)
table = rng.integers(0, 10, size=(4, 3))

# 3x3 십자가 패턴(중앙과 상하좌우가 1, 모서리가 0)
cross_pattern = np.array(
    [
        [0, 1, 0],
        [1, 1, 1],
        [0, 1, 0],
    ],
    dtype=int,
)

print("=== 1. 배열 생성 및 속성 확인 ===")
for name, arr in [
    ("theta", theta),
    ("grid_x", grid_x),
    ("grid_y", grid_y),
    ("table", table),
    ("cross_pattern", cross_pattern),
]:
    print(f"[{name}] shape={arr.shape}, ndim={arr.ndim}, dtype={arr.dtype}")


# ==========================================
# 2. shape 바꾸기와 선택
# ==========================================
print("\n=== 2. shape 바꾸기 및 선택 ===")
reshape_2_6 = table.reshape(2, 6)
reshape_flat = table.reshape(-1)
transposed_table = table.T
col_1 = table[:, 1]
sliced_step = table[::2, :2]
col_1_t = table[:, 1].T

print("table.reshape(2, 6).shape:", reshape_2_6.shape)
print("table.reshape(-1).shape:", reshape_flat.shape)
print("table.T.shape:", transposed_table.shape)
print("table[:, 1].shape:", col_1.shape)
print("table[::2, :2].shape:", sliced_step.shape)
print("table[:, 1].T.shape:", col_1_t.shape)


# ==========================================
# 3. 요소별 곱과 행렬 곱
# ==========================================
print("\n=== 3. 요소별 곱(*)과 행렬 곱(@) ===")
mat_a = np.array([[1, 2], [3, 4]])
mat_b = np.array([[5, 6], [7, 8]])

elem_mul_2x2 = mat_a * mat_b
matmul_2x2 = mat_a @ mat_b

print("(2, 2) 요소별 곱 (*):\n", elem_mul_2x2)
print("(2, 2) 행렬 곱 (@):\n", matmul_2x2)

# cross_pattern과 요소별 곱 후 합이 각각 5와 1이 되도록 필터 구성
cross_filter = np.array(
    [
        [0, 1, 0],
        [1, 1, 1],
        [0, 1, 0],
    ],
    dtype=int,
)
x_filter = np.array(
    [
        [0, 0, 0],
        [0, 1, 0],
        [0, 0, 0],
    ],
    dtype=int,
)

score_cross = int(np.sum(cross_pattern * cross_filter))
score_x = int(np.sum(cross_pattern * x_filter))

print(f"score_cross = {score_cross}, score_x = {score_x}")

arr_3x2 = np.ones((3, 2), dtype=int)
arr_4x2 = np.ones((4, 2), dtype=int)

matmul_valid = table @ arr_3x2
print("table @ arr_3x2 shape:", matmul_valid.shape)

try:
    _ = table @ arr_4x2
except ValueError as err:
    print("table @ arr_4x2 ValueError 원문:", err)


# ==========================================
# 4. 브로드캐스팅과 평균 빼기
# ==========================================
print("\n=== 4. 브로드캐스팅 가능 여부 확인 ===")
broadcast_pairs = [
    ("pair_1: (4, 3) + (4,)", np.zeros((4, 3), dtype=int), np.zeros((4,), dtype=int)),
    ("pair_2: (4, 3) + (4, 1)", np.zeros((4, 3), dtype=int), np.zeros((4, 1), dtype=int)),
    ("pair_3: (4,) + (4, 1)", np.zeros((4,), dtype=int), np.zeros((4, 1), dtype=int)),
    ("pair_4: (4, 3) + (3,)", np.zeros((4, 3), dtype=int), np.zeros((3,), dtype=int)),
    ("pair_5: (4, 3) + (1, 3)", np.zeros((4, 3), dtype=int), np.zeros((1, 3), dtype=int)),
    ("pair_6: (4, 3) + (3, 4)", np.zeros((4, 3), dtype=int), np.zeros((3, 4), dtype=int)),
]

for label, left_arr, right_arr in broadcast_pairs:
    try:
        res = left_arr + right_arr
        print(f"{label} -> 성공, shape={res.shape}")
    except ValueError as err:
        print(f"{label} -> 실패, ValueError 원문: {err}")

print("\n=== 4-2. 브로드캐스팅으로 평균 빼기 ===")
col_mean = table.mean(axis=0)
# 정수형 table에 -= col_mean을 직접 쓰면 자료형 오류가 발생하므로 새 배열 centered 생성
centered = table - col_mean
col_means_after = centered.mean(axis=0)
is_col_mean_zero = bool(np.allclose(col_means_after, 0.0))

print("centered.shape:", centered.shape)
print("centered 열 평균:", col_means_after)
print("열 평균이 모두 0인가?:", is_col_mean_zero)

row_mean = table.mean(axis=1)  # shape (4,)
try:
    _ = table - row_mean
except ValueError as err:
    print("table - row_mean (4,) ValueError 원문:", err)

row_mean_col = row_mean.reshape(4, 1)
row_centered = table - row_mean_col
print("row_mean.reshape(4, 1) 차감 결과 shape:", row_centered.shape)


# ==========================================
# 5. 반복문과 배열 연산 비교
# ==========================================
print("\n=== 5. 반복문 vs 배열 연산 점수 및 실행 시간 비교 ===")
bench_rng = np.random.default_rng(123)
mat_25_a = bench_rng.integers(0, 2, size=(25, 25))
mat_25_b = bench_rng.integers(0, 2, size=(25, 25))


def calc_loop_score(a: np.ndarray, b: np.ndarray) -> int:
    total = 0
    rows, cols = a.shape
    for r in range(rows):
        for c in range(cols):
            total += int(a[r, c]) * int(b[r, c])
    return total


def calc_array_score(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.sum(a * b))


loop_score = calc_loop_score(mat_25_a, mat_25_b)
array_score = calc_array_score(mat_25_a, mat_25_b)

print(f"loop_score = {loop_score}, array_score = {array_score}, 일치 여부 = {loop_score == array_score}")

repeat_count = 1000

start_loop = time.perf_counter()
for _ in range(repeat_count):
    calc_loop_score(mat_25_a, mat_25_b)
elapsed_loop_ms = ((time.perf_counter() - start_loop) / repeat_count) * 1000.0

start_array = time.perf_counter()
for _ in range(repeat_count):
    calc_array_score(mat_25_a, mat_25_b)
elapsed_array_ms = ((time.perf_counter() - start_array) / repeat_count) * 1000.0

print(f"반복문 1회 평균 실행 시간: {elapsed_loop_ms:.4f} ms ({repeat_count}회 기준)")
print(f"배열 연산 1회 평균 실행 시간: {elapsed_array_ms:.4f} ms ({repeat_count}회 기준)")


# ==========================================
# [보너스] 3차원 배열 (4, 3, 2) 축별 평균
# ==========================================
print("\n=== [보너스] (4, 3, 2) 배열 축별 평균 shape ===")
arr_3d = rng.random((4, 3, 2))
print("axis=0 평균 shape:", arr_3d.mean(axis=0).shape)
print("axis=1 평균 shape:", arr_3d.mean(axis=1).shape)
print("axis=2 평균 shape:", arr_3d.mean(axis=2).shape)
