from .db import insert

PROBLEMS = [
    (
        "substring",
        "algorithm",
        "无重复字符的最长子串",
        "给定字符串，返回不含重复字符的最长连续子串长度。",
        "s: str → int",
        "记录上次出现的位置并移动左边界。",
        """def solve(s):
    left = best = 0
    last = {}
    for right, ch in enumerate(s):
        left = max(left, last.get(ch, -1) + 1)
        last[ch] = right
        best = max(best, right - left + 1)
    return best""",
        [[["abcabcbb"], 3], [[""], 0], [["abba"], 2]],
        [],
    ),
    (
        "rotated",
        "algorithm",
        "搜索旋转排序数组",
        "互异升序数组经过旋转，返回目标的下标，缺失返回 -1。",
        "nums, target → int",
        "每轮至少有一半有序。",
        """def solve(nums, target):
    lo, hi = 0, len(nums)-1
    while lo <= hi:
        mid = (lo+hi)//2
        if nums[mid] == target:
            return mid
        if nums[lo] <= nums[mid]:
            left = nums[lo] <= target < nums[mid]
        else:
            left = not nums[mid] < target <= nums[hi]
        if left:
            hi = mid-1
        else:
            lo = mid+1
    return -1""",
        [[[[4, 5, 6, 7, 0, 1, 2], 0], 4], [[[1], 2], -1], [[[], 0], -1]],
        [],
    ),
    (
        "courses",
        "algorithm",
        "课程表",
        "给定课程数及 [课程, 前置课程] 边，判断能否全部完成。",
        "n, prerequisites → bool",
        "把入度为零的课程加入队列。",
        """from collections import deque
def solve(n, prerequisites):
    edges = [[] for _ in range(n)]
    degree = [0]*n
    for course, prior in prerequisites:
        edges[prior].append(course)
        degree[course] += 1
    ready = deque(i for i in range(n) if not degree[i])
    done = 0
    while ready:
        done += 1
        for child in edges[ready.popleft()]:
            degree[child] -= 1
            if not degree[child]:
                ready.append(child)
    return done == n""",
        [[[2, [[1, 0]]], True], [[2, [[1, 0], [0, 1]]], False], [[3, []], True]],
        [],
    ),
    (
        "softmax",
        "operator",
        "数值稳定 Softmax",
        "计算一维 logits 的归一化指数，避免上溢。",
        "x: list[float] → 概率向量",
        "先减去最大值。",
        """import numpy as np
def solve(x):
    exp = np.exp(np.asarray(x) - np.max(x))
    return exp / exp.sum()""",
        [
            [[[0, 0]], [0.5, 0.5]],
            [[[1000.0, 1001.0, 1002.0]], [0.0900305732, 0.2447284711, 0.6652409558]],
            [[[-1000.0]], [1.0]],
        ],
        ["softmax-concept"],
    ),
    (
        "gemm",
        "operator",
        "分块矩阵乘法 Tiled GEMM",
        "按块计算 A @ B，处理不足整块的边界。",
        "A[m,k], B[k,n] → C[m,n]",
        "分块累加 K 维的局部乘积。",
        """import numpy as np
def solve(a, b):
    a, b = np.asarray(a), np.asarray(b)
    out = np.zeros((len(a), b.shape[1]))
    for i in range(0, len(a), 2):
        for j in range(0, b.shape[1], 2):
            for k in range(0, len(b), 2):
                out[i:i+2,j:j+2] += a[i:i+2,k:k+2] @ b[k:k+2,j:j+2]
    return out""",
        [[[[[1, 2, 3]], [[1, 0], [0, 1], [2, 2]]], [[7, 8]]], [[[[2]], [[3]]], [[6]]]],
        ["kv-cache"],
    ),
    (
        "attention",
        "operator",
        "Scaled Dot-Product Attention",
        "计算无掩码单头注意力，每行沿键维归一化。",
        "Q[t,d], K[s,d], V[s,v] → O[t,v]",
        "按 sqrt(d) 缩放点积。",
        """import numpy as np
def solve(q, k, v):
    q, k, v = map(np.asarray, (q,k,v))
    scores = q @ k.T / np.sqrt(q.shape[-1])
    weights = np.exp(scores - scores.max(axis=-1,keepdims=True))
    return weights / weights.sum(axis=-1,keepdims=True) @ v""",
        [
            [[[[0, 0]], [[1, 0], [0, 1]], [[2], [4]]], [[3]]],
            [[[[1]], [[0], [1]], [[0], [1]]], [[0.73105858]]],
        ],
        ["kv-cache", "softmax-concept"],
    ),
]


def seed_problems(db):
    for key, category, title, prompt, spec, hint, ref, cases, related in PROBLEMS:
        signature = next(line for line in ref.splitlines() if line.startswith("def "))
        insert(
            db,
            "practice_problems",
            id=key,
            category=category,
            title=title,
            prompt_md=prompt,
            io_spec=spec,
            examples_json=[{"input": cases[0][0], "expected": cases[0][1]}],
            starter_code=signature + "\n    pass\n",
            hints_json=[hint],
            reference_code=ref,
            test_suite_py="CASES = " + repr(cases),
            related_entry_ids_json=related,
        )
