//! Replica extension of the official protocol (0.25.1 base, official v79).
use duck_ipc_proto::{API_VERSION, Request};

#[test]
fn experimental_feetech_runtime_has_an_explicit_api_version() {
    assert_eq!(API_VERSION, 82);
}

#[test]
fn follow_image_error_distinguishes_centred_from_unavailable() {
    use duck_ipc_proto::FollowState;
    let legacy: FollowState = serde_json::from_str(r#"{"target":"person"}"#).unwrap();
    let encoded = serde_json::to_value(&legacy).unwrap();
    assert!(encoded.get("sample_seq").is_none());
    assert!(encoded.get("image_error_frac").is_none());
    let live = FollowState {
        image_error_frac: Some(0.0),
        frame_seq: Some(42),
        sample_seq: Some(42),
        ..legacy
    };
    let value = serde_json::to_value(&live).unwrap();
    assert_eq!(value["image_error_frac"], 0.0);
    assert_eq!(value["sample_seq"], 42);
    assert_eq!(value["frame_seq"], 42);
    assert!(value.get("braking").is_none());
    assert_eq!(serde_json::from_value::<FollowState>(value).unwrap(), live);
}

#[test]
fn legacy_maps_have_no_identity_or_inferred_stop_ids() {
    use duck_ipc_proto::{MapGridResult, MapStatusResult};

    let status: MapStatusResult =
        serde_json::from_str(r#"{"state":{"keyframes":1,"lost":"boot"}}"#).unwrap();
    assert_eq!(status.state.keyframes, 1);
    assert!(status.map_key.is_none());
    let grid: MapGridResult =
        serde_json::from_str(r#"{"cells":".","width":1,"height":1,"keyframes":[{"x":0.3}]}"#)
            .unwrap();
    assert_eq!(grid.keyframes[0].x, 0.3);
    assert!(grid.map_key.is_none() && grid.keyframe_ids.is_empty());
}

#[test]
fn raw_subscription_is_a_typed_route_and_rejects_unknown_parameters() {
    let request: Request = serde_json::from_str(
        r#"{"jsonrpc":"2.0","id":1,"method":"robot.rawSubscribe","params":{}}"#,
    )
    .unwrap();
    assert!(request.as_call().is_ok());
    let malformed: Request = serde_json::from_str(
        r#"{"jsonrpc":"2.0","id":2,"method":"robot.rawSubscribe","params":{"unexpected":1}}"#,
    )
    .unwrap();
    assert_eq!(
        malformed.as_call().unwrap_err().code,
        duck_ipc_proto::code::INVALID_PARAMS
    );
}

#[test]
fn replica_roller_readback_coexists_with_official_soccer_and_autonomy() {
    let mode: duck_ipc_proto::ModeResult = serde_json::from_str(
        r#"{"mode":"roller","roller_action":"crouch","soccer":{"active":true,"autonomous":false},"autonomous":true}"#,
    )
    .unwrap();
    assert_eq!(mode.roller_action.as_deref(), Some("crouch"));
    assert!(mode.soccer.unwrap().active);
    assert!(mode.autonomous);
}

#[test]
fn passive_look_has_an_optional_but_complete_observation() {
    use duck_ipc_proto::{FollowState, ObjectsSeen, SummonObservation};
    let legacy: FollowState = serde_json::from_str(r#"{"passive":true}"#).unwrap();
    assert!(legacy.summon.is_none());
    assert!(
        serde_json::to_value(&legacy)
            .unwrap()
            .get("summon")
            .is_none()
    );
    let old_frame: ObjectsSeen =
        serde_json::from_str(r#"{"objects":[],"frame":[720,1280],"took_ms":12.3,"hz":8}"#).unwrap();
    assert_eq!(old_frame.capture_ns, 0);
    let current = FollowState {
        summon: Some(SummonObservation {
            seq: 7,
            age_ms: 93,
            people: 1,
            faces: 0,
            boxes: [None; 4],
            valid: true,
            score: 0.875,
            ray: [0.15, -0.20],
            foot_ray: [0.14, 0.55],
            clipped: false,
        }),
        ..legacy
    };
    let value = serde_json::to_value(&current).unwrap();
    assert_eq!(
        value["summon"],
        serde_json::json!({
            "seq":7,"age_ms":93,"people":1,"faces":0,"valid":true,"score":0.875,
            "ray":[0.15,-0.2],"foot_ray":[0.14,0.55],"clipped":false
        })
    );
    assert_eq!(
        serde_json::from_value::<FollowState>(value).unwrap(),
        current
    );
}

#[test]
fn passive_boxes_are_optional_with_fixed_slots() {
    use duck_ipc_proto::{SummonBox, SummonObservation};
    let m = SummonObservation {
        people: 3,
        faces: 1,
        boxes: [
            Some(SummonBox {
                bounds: [-0.125, 0.25, 0.5, 1.25],
                score: 1.125,
            }),
            Some(SummonBox {
                bounds: [0.25, 0., 0.75, 0.5],
                score: 0.75,
            }),
            Some(SummonBox {
                bounds: [0.25, 0.25, 0.5, 0.5],
                score: 0.875,
            }),
            None,
        ],
        ..Default::default()
    };
    let mut value = serde_json::to_value(m).unwrap();
    assert_eq!(
        value["boxes"],
        serde_json::json!([
            {"box":[-0.125,0.25,0.5,1.25],"score":1.125},
            {"box":[0.25,0.0,0.75,0.5],"score":0.75},
            {"box":[0.25,0.25,0.5,0.5],"score":0.875},
            null
        ])
    );
    assert_eq!(
        serde_json::from_value::<SummonObservation>(value.clone()).unwrap(),
        m
    );
    value["boxes"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::Value::Null);
    assert!(serde_json::from_value::<SummonObservation>(value).is_err());
}
