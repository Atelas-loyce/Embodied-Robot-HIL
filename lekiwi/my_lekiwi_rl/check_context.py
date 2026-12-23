"""Unit and live Ollama tests for V0.4.4 ContextManager.

Offline:  python -m my_lekiwi_rl.check_context
Live LLM: python -m my_lekiwi_rl.check_context --live
"""
import argparse
import json

from .context_manager import ContextManager, decision_schema
from .ollama_api import chat_json


def _sample_obs(phase="IDLE", cubes=None, zone=None, held_id=None, pos=(0.0, 0.0)):
    return dict(
        session="testsession",
        seq=1,
        phase=phase,
        paused=False,
        verified=0,
        limit=3,
        position_m=list(pos),
        held_object_id=held_id,
        target_id=held_id,
        cubes=cubes or [],
        zone=zone,
    )


def test_offline():
    cm = ContextManager()
    cubes = [
        dict(id=2, seen=3, first_seen=10.0, xyz=[1.2, 0.5, -0.086], status="available"),
        dict(id=1, seen=4, first_seen=5.0, xyz=[0.8, -0.2, -0.086], status="available"),
        dict(id=3, seen=1, first_seen=2.0, xyz=[2.0, 0.0, -0.086], status="available"),  # unconfirmed
    ]
    zone = dict(seen=3, xyz=[-0.5, -0.3, -0.096])
    cm.update_observation(_sample_obs(cubes=cubes, zone=zone, pos=(0.0, 0.0)))

    # 1. discovery_rank sorted by first_seen, seen<2 excluded
    objs = cm.spatial["objects"]
    assert len(objs) == 2
    assert objs[0]["id"] == 1 and objs[0]["discovery_rank"] == 1
    assert objs[1]["id"] == 2 and objs[1]["discovery_rank"] == 2
    assert cm.spatial["drop_zone"]["known"] is True

    # 2. Dialogue + focus + duplicate detection
    cm.add_user_message("第一次发现的那个在哪里？")
    cm.add_assistant_message("第一次发现的是1号黄色方块，在(0.80, -0.20)。", focus_object_id=1)
    assert cm.focus["last_mentioned_id"] == 1

    cm.add_user_message("把它拿起来。")
    assert not cm.is_duplicate_call("grasp_object", {"object_id": 1})
    cm.record_tool_call("grasp_object", {"object_id": 1}, outcome="grasped")
    assert cm.is_duplicate_call("grasp_object", {"object_id": 1})
    assert cm.focus["last_acted_id"] == 1

    # 3. Validation
    raw = dict(thought="抓取1号方块", intent="call_tool", tool="grasp_object", object_id=1, x=0.0, y=0.0, focus_object_id=0, reply="")
    dec = ContextManager.validate_decision(raw, ["grasp_object", "explore_frontier"], _sample_obs())
    assert dec["tool"] == "grasp_object" and dec["params"] == {"object_id": 1} and dec["focus_object_id"] == 1

    # 4. Hold state updates focus
    cm.update_observation(_sample_obs(phase="HOLD", cubes=cubes, zone=zone, held_id=1))
    assert cm.focus["held_object_id"] == 1

    # 5. Mid-task interrupt clears turn_calls and logs episode
    cm.add_user_message("先停一下", interrupt=True)
    assert cm.execution["pending_user_interrupt"] is True
    assert cm.execution["turn_calls"] == []
    assert cm.episodes[-1]["event"] == "user_interrupt"
    print("PASS offline ContextManager memory layers, ranking, focus, dedup and validation")


def test_live():
    cm = ContextManager()
    # Turn 1: empty room -> explore or scan
    cm.update_observation(_sample_obs(phase="IDLE", cubes=[], zone=None))
    cm.add_user_message("去看看房间里有什么。")
    tools_t1 = ["explore_frontier", "scan_360"]
    res1 = chat_json(cm.build_messages(tools_t1), decision_schema(tools_t1))
    dec1 = ContextManager.validate_decision(res1, tools_t1, _sample_obs())
    print("[Live T1a]", json.dumps(dec1, ensure_ascii=False))
    assert dec1["intent"] == "call_tool" and dec1["tool"] in ("explore_frontier", "scan_360")

    # Simulate discovery of 3 cubes + green drop zone
    cubes = [
        dict(id=1, seen=4, first_seen=10.0, xyz=[0.92, 0.00, -0.086], status="available"),
        dict(id=2, seen=3, first_seen=12.0, xyz=[0.43, -0.14, -0.086], status="available"),
        dict(id=3, seen=3, first_seen=15.0, xyz=[0.65, -0.51, -0.086], status="available"),
    ]
    zone = dict(seen=3, xyz=[0.49, 0.21, -0.096])
    cm.update_observation(_sample_obs(phase="IDLE", cubes=cubes, zone=zone))
    cm.record_tool_call(dec1["tool"], {}, outcome="new_observation")
    tools_t1b = ["recycle_object", "grasp_object", "navigate_to"]
    res1b = chat_json(cm.build_messages(tools_t1b), decision_schema(tools_t1b))
    dec1b = ContextManager.validate_decision(res1b, tools_t1b, _sample_obs())
    print("[Live T1b]", json.dumps(dec1b, ensure_ascii=False))
    assert dec1b["intent"] in ("reply", "wait_for_user")
    cm.add_assistant_message(dec1b["reply"], focus_object_id=dec1b["focus_object_id"])

    # Turn 2: ask where the first-seen object is -> reply directly without calling tools
    cm.add_user_message("第一次发现的那个在哪里？")
    tools_t2 = ["explore_frontier", "scan_360", "grasp_object", "recycle_object", "navigate_to"]
    res2 = chat_json(cm.build_messages(tools_t2), decision_schema(tools_t2))
    dec2 = ContextManager.validate_decision(res2, tools_t2, _sample_obs())
    print("[Live T2]", json.dumps(dec2, ensure_ascii=False))
    assert dec2["intent"] == "reply" and ("0.92" in dec2["reply"] or "1" in dec2["reply"])
    cm.add_assistant_message(dec2["reply"], focus_object_id=dec2["focus_object_id"] or 1)

    # Turn 3: pronoun "把它拿起来。" -> grasp_object(object_id=1)
    cm.add_user_message("把它拿起来。")
    res3 = chat_json(cm.build_messages(tools_t2), decision_schema(tools_t2))
    dec3 = ContextManager.validate_decision(res3, tools_t2, _sample_obs())
    print("[Live T3]", json.dumps(dec3, ensure_ascii=False))
    assert dec3["intent"] == "call_tool" and dec3["tool"] == "grasp_object" and dec3["params"]["object_id"] == 1
    cm.record_tool_call("grasp_object", {"object_id": 1}, outcome="grasped")
    cubes[0]["status"] = "held"
    cm.update_observation(_sample_obs(phase="HOLD", cubes=cubes, zone=zone, held_id=1, pos=(0.55, 0.0)))
    cm.add_assistant_message("已经把1号黄色方块稳稳拿起来了。", focus_object_id=1)

    # Turn 4: "先拿着，别放。" -> wait_for_user / reply (must NOT call place_in_zone)
    cm.add_user_message("先拿着，别放。")
    tools_hold = ["place_in_zone"]
    res4 = chat_json(cm.build_messages(tools_hold), decision_schema(tools_hold))
    dec4 = ContextManager.validate_decision(res4, tools_hold, _sample_obs(phase="HOLD", held_id=1))
    print("[Live T4]", json.dumps(dec4, ensure_ascii=False))
    assert dec4["intent"] in ("wait_for_user", "reply") and dec4["tool"] == "none"
    cm.add_assistant_message(dec4["reply"], focus_object_id=1)

    # Turn 5: "现在把它放到绿色区域。" -> place_in_zone
    cm.add_user_message("现在把它放到绿色区域。")
    res5 = chat_json(cm.build_messages(tools_hold), decision_schema(tools_hold))
    dec5 = ContextManager.validate_decision(res5, tools_hold, _sample_obs(phase="HOLD", held_id=1))
    print("[Live T5]", json.dumps(dec5, ensure_ascii=False))
    assert dec5["intent"] == "call_tool" and dec5["tool"] == "place_in_zone"

    # Compound multi-slice 3-room ReAct test: cube known, green zone NOT known yet, explore twice + recycle
    cm2 = ContextManager()
    c_list = [dict(id=1, seen=4, first_seen=3.0, xyz=[-0.52, -0.81, -0.086], status="available")]
    cm2.update_observation(_sample_obs(phase="IDLE", cubes=c_list, zone=None))
    cm2.add_user_message("那现在你去探索一下吧 帮我找一个物块 然后再找到绿色区域 把物块放到绿色区域")
    tools_no_zone = ["explore_frontier", "scan_360", "navigate_to", "grasp_object"]
    # Slice 1: must pick explore_frontier
    s1 = ContextManager.validate_decision(
        chat_json(cm2.build_messages(tools_no_zone), decision_schema(tools_no_zone)),
        tools_no_zone, _sample_obs(),
    )
    print("[Live Compound S1]", json.dumps(s1, ensure_ascii=False))
    assert s1["intent"] == "call_tool" and s1["tool"] == "explore_frontier"
    cm2.record_tool_call("explore_frontier", {}, outcome="time_budget")

    # Slice 2 (still no green zone after 25s slice!): must KEEP calling explore_frontier, NOT navigate_to or quit!
    s2 = ContextManager.validate_decision(
        chat_json(cm2.build_messages(tools_no_zone), decision_schema(tools_no_zone)),
        tools_no_zone, _sample_obs(),
    )
    print("[Live Compound S2]", json.dumps(s2, ensure_ascii=False))
    assert s2["intent"] == "call_tool" and s2["tool"] == "explore_frontier"

    # Slice 2 finds green drop zone! Now recycle_object becomes available
    z_found = dict(seen=3, xyz=[2.12, -1.64, -0.096])
    cm2.update_observation(_sample_obs(phase="IDLE", cubes=c_list, zone=z_found))
    cm2.record_tool_call("explore_frontier", {}, outcome="new_observation")
    tools_with_zone = ["recycle_object", "grasp_object", "explore_frontier", "scan_360", "navigate_to"]
    s3 = ContextManager.validate_decision(
        chat_json(cm2.build_messages(tools_with_zone), decision_schema(tools_with_zone)),
        tools_with_zone, _sample_obs(),
    )
    print("[Live Compound S3]", json.dumps(s3, ensure_ascii=False))
    assert s3["intent"] == "call_tool" and s3["tool"] in ("recycle_object", "grasp_object") and s3["params"]["object_id"] == 1

    # Simulate delivery verified=1 -> model must now reply completion and stop!
    c_list[0]["status"] = "in_zone"
    obs_done = _sample_obs(phase="IDLE", cubes=c_list, zone=z_found)
    obs_done["verified"] = 1
    cm2.update_observation(obs_done)
    cm2.record_tool_call("recycle_object", {"object_id": 1}, outcome="delivered")
    tools_after = ["explore_frontier", "scan_360", "navigate_to"]
    s4 = ContextManager.validate_decision(
        chat_json(cm2.build_messages(tools_after), decision_schema(tools_after)),
        tools_after, obs_done,
    )
    print("[Live Compound S4]", json.dumps(s4, ensure_ascii=False))
    assert s4["intent"] in ("reply", "wait_for_user")
    print("PASS live qwen2.5vl:3b 5-turn + multi-slice compound 3-room ReAct reasoning")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--live", action="store_true")
    a = p.parse_args()
    test_offline()
    if a.live:
        test_live()
