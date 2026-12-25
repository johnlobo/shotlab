from shotlab.config import Config
from shotlab.report import assess_value, build_report, consistency_rating


def test_assess_value():
    assert assess_value(170, (160, 180), 5) == "ok"
    assert assess_value(157, (160, 180), 5) == "near"
    assert assess_value(150, (160, 180), 5) == "out"
    assert assess_value(None, (160, 180), 5) == "na"
    assert assess_value(0.9, None, 5) == "info"


def test_consistency_rating():
    assert consistency_rating(3, (4, 8)) == "buena"
    assert consistency_rating(6, (4, 8)) == "aceptable"
    assert consistency_rating(9, (4, 8)) == "irregular"
    assert consistency_rating(None, (4, 8)) is None


def _shot(i, elbow, knee, conf=1.0, view="side"):
    return {"index": i, "confidence": conf, "view_estimate": {"view": view},
            "metrics": {"elbow_at_release_deg": elbow, "knee_flexion_deg": knee,
                        "release_height_rel_stature": 1.2, "load_to_release_s": 0.6}}


def test_report_side_view_statuses_consistency_and_exclusion():
    analysis = {"session": {"fps": 120}, "view_estimate": {"view": "side"},
                "shots": [_shot(1, 172, 40), _shot(2, 170, 15), _shot(3, 174, 42), _shot(4, 120, 5, conf=0.2)]}
    r = build_report(analysis, Config())
    s = r["shots"]
    assert [x["assessment"]["elbow_at_release_deg"] for x in s[:3]] == ["ok", "ok", "ok"]
    assert s[1]["assessment"]["knee_flexion_deg"] == "out"
    assert s[3]["included"] is False  # confianza baja: no cuenta
    c = r["consistency"]["elbow_at_release_deg"]
    assert c["n"] == 3 and abs(c["mean"] - 172) < 1e-6 and c["rating"] == "buena"
    texts = " ".join(o["text"] for o in r["observations"])
    assert "Flexión de rodillas" in texts and "2 de 3" in texts
    assert "confianza baja" in texts


def test_report_non_side_view_is_not_judged():
    analysis = {"session": {"fps": 30}, "view_estimate": {"view": "diagonal", "yaw_deg": 50},
                "shots": [_shot(1, 172, 11, view="diagonal"), _shot(2, 171, 14, view="diagonal")]}
    r = build_report(analysis, Config())
    assert r["shots"][0]["assessment"]["knee_flexion_deg"] == "approx"
    assert not any(o["level"] == "bad" for o in r["observations"])
    assert any("diagonal" in o["text"] for o in r["observations"])


def _hand_texts(**analysis):
    from shotlab.report import hand_observations

    return " ".join(o["text"] for o in hand_observations({"session": {"view": "side"}, **analysis}))


def test_camera_on_the_wrong_side_and_doubtful_hand():
    right = {"side": "right", "source": "parametro"}
    auto_left = {"side": "left", "source": "auto", "confidence": 0.29}
    hidden = _hand_texts(hand=right, arm_visibility={"right": 0.1, "left": 1.0})
    assert "lado contrario" in hidden and "derecho" in hidden and "10%" in hidden
    assert _hand_texts(hand=right, arm_visibility={"right": 0.9, "left": 0.1}) == ""
    seen_left = {"right": 0.2, "left": 0.85}
    assert "confirma la mano" in _hand_texts(hand=auto_left, arm_visibility=seen_left)
    assert _hand_texts(hand=dict(auto_left, source="parametro"), arm_visibility=seen_left) == ""  # ya confirmada
    cams = [{"camera": "trasera", "side": "right", "confidence": 0.89}]
    assert "no coinciden" in _hand_texts(hand=auto_left, arm_visibility=seen_left, camera_hands=cams)
    assert "no coinciden" not in _hand_texts(hand=auto_left, camera_hands=[dict(cams[0], confidence=0.2)])
    # En una cámara trasera no tiene sentido hablar del lado
    assert _hand_texts(session={"view": "back"}, hand=right, arm_visibility={"right": 0.1, "left": 1.0}) == ""


def test_manual_result_counts_even_with_low_confidence():
    shots = [dict(_shot(1, 170, 40, conf=0.2), made=True, made_source="manual:lateral"),
             dict(_shot(2, 170, 40, conf=0.2), made=True, made_source="auto")]
    r = build_report({"session": {"fps": 60}, "view_estimate": {"view": "side"}, "shots": shots}, Config())
    assert any("Aciertos: 1 de 1" in o["text"] and "1 sin determinar" in o["text"] for o in r["observations"])
