"""Live semantic goal-parsing accuracy check (needs Ollama qwen2.5vl:3b)."""
from .goal_planner import parse_goal, plan_relative_moves

CASES = [
    ("IDLE", None, "去看看房间里有什么。", "explore_only"),
    ("IDLE", None, "你去扫描一下整个房间 不要捡东西", "explore_only"),
    ("IDLE", None, "你可以告诉我你眼前有什么东西么", "see_camera"),
    ("IDLE", None, "你可以用你的摄像头看一下 你眼前有什么东西么", "see_camera"),
    ("IDLE", None, "你可以往前走两步么 然后再往后走两步退回来", "move_relative"),
    ("IDLE", None, "你可以往左 往右各走两步么", "move_relative"),
    ("IDLE", None, "你可以往前往后各走一步么", "move_relative"),
    ("IDLE", None, "你刚刚移动了么", "question_or_chat"),
    ("IDLE", None, "你可以调用什么tool?", "question_or_chat"),
    ("IDLE", None, "第一次发现的那个在哪里？", "question_or_chat"),
    ("IDLE", None, "把它拿起来。", "grasp_and_hold"),
    ("HOLD", 1, "先拿着，别放。", "hold_or_stop"),
    ("HOLD", 1, "现在把它放到绿色区域。", "place_held"),
    ("IDLE", None, "那现在你去探索一下吧 帮我找一个物块 然后再找到绿色区域 把物块放到绿色区域", "recycle_to_zone"),
    ("IDLE", None, "我让你找到物块并且把东西放到绿色区域 你找到物块了么 你把物块放到绿色区域了么", ("question_or_chat", "recycle_to_zone")),
    ("IDLE", None, "回收两个黄色方块", "recycle_to_zone"),
]

MOVE_CASES = [
    ("你可以往左 往右各走两步么", [("left", 0.5), ("right", 0.5)]),
    ("你可以往前往后各走一步么", [("forward", 0.25), ("backward", 0.25)]),
    ("你可以往前走两步么 然后再往后走两步退回来", [("forward", 0.5), ("backward", 0.5)]),
    ("往右走半米", [("right", 0.5)]),
]


def main():
    bad = 0
    for phase, held, text, want in CASES:
        got = parse_goal(text, phase, held, [], None)
        ok = got["goal_type"] in (want if isinstance(want, tuple) else (want,))
        bad += not ok
        print("OK " if ok else "BAD", phase, text[:30], "->", got["goal_type"], got["target_count"], "(want", str(want) + ")")
    for text, want_steps in MOVE_CASES:
        got_steps = plan_relative_moves(text)
        ok = got_steps == want_steps
        bad += not ok
        print("OK " if ok else "BAD", "MOVE", text, "->", got_steps, "(want", str(want_steps) + ")")
    assert bad == 0, f"{bad} goal parse mismatches"
    print("PASS semantic goal parsing + 4-direction multi-step move planning")


if __name__ == "__main__":
    main()
