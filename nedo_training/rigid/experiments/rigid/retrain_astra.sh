#!/usr/bin/env bash
# Launch from the repository root in a GPU-claimed shell.
# Usage: PYTHON=/path/to/python bash experiments/rigid/retrain_astra.sh baseline NEW_OUTPUT TRAIN_BANK [trainer options]
set -euo pipefail
stage=${1:?stage required}
output=${2:?new output directory required}
bank=${3:?training bank required}
model_args=(--rigid-baseline --initial-linear-scale 0.0001 --initial-rotational-scale 0.0001)
if [[ -e "$output" ]]; then
    echo "Choose a new output directory to preserve the existing run." >&2
    exit 2
fi
sources=(
    scene_cable_pile scene_cable_twist scene_cable_bend_stiffness scene_cable_y_junction
    scene_cable_cross_slide_table scene_cable_bundle_hysteresis scene_cable_michell_threshold scene_cable_twist_transfer
    scene_pyramid scene_basic_heightfield scene_domino_spiral scene_basic_shapes scene_basic_shapes_vbd
    scene_basic_joints scene_newton_cradle scene_basic_conveyor scene_basic_conveyor_forces scene_basic_urdf
    scene_kamino_basic_fourbar scene_basic_pendulum robot_cartpole_0 scene_vbd_rigid_rigid_contact
    scene_cable_plectoneme scene_basic_dzhanibekov scene_cable_twist_buckling scene_cable_torsion_material_mapping
    scene_cable_bend_twist_analytic scene_cable_dahl_hysteresis scene_robot_ur10 scene_basic_mimic_joint
    scene_controller_joint_impedance_heterogeneous
)
case "$stage" in
    baseline)
        sources+=(scene_kamino_basic_heterogeneous scene_robot_anymal_d scene_robot_allegro_hand
                  scene_sensor_contact scene_sensor_imu scene_robot_g1 scene_robot_h1 scene_ik_cube_stacking
                  scene_kamino_robot_dr_legs robot_anymal_d_0 robot_g1_0)
        run=(--seed 394327 --steps 1000000 --rate 0.000035 --save-every 5000)
        budgets=(1 1 2 2 4 5 5 5 10 10 20 30)
        ;;
    *) echo "Unknown stage $stage" >&2; exit 2 ;;
esac
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-python}" -u train_rigid.py --output "$output" --assets "$bank" "${model_args[@]}" \
    --worlds 80 --pulse-worlds 12 --world-root .25 --floating .2 --drives .5 --joints all \
    --k-lin 30 6e7 --k-ang 30 6e6 --k-contact 300 3e8 --damping .85 --contact-scale-start 1 \
    --dt-range 0.001 0.020 --short-horizons --asset-spread 100 --asset-limits --authored-share .65 \
    --asset-worlds "${#sources[@]}" --asset-names "${sources[@]}" --budgets "${budgets[@]}" --log-every 25 "${run[@]}" "${@:4}"
