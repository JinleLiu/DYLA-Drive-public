"""Shared causal feature ordering, independent of simulator and teacher runtimes."""
BASE_NAMES=('collision','dac','direction','progress_m','pdm_ttc','pdm_comfort','native_score','ttc_s','min_clear_m','jerk_margin','acc_margin',
       'first_acc_change','mean_forward_speed','suffix_error_m','min_time_gap','post_acc_peak','post_jerk_peak','route_fraction',
       'current_speed','current_acc','current_jerk','lead_gap','lead_speed','conflict_entry_s','conflict_exit_s','actor_count','red_ahead',
       'turn_angle','limit','speed_recovery','actor_track_speed_delta','solver_ok','option')
NAMES=BASE_NAMES+('closest_is_lead','closest_matches_native','closest_long_m','closest_lat_m','closest_forward_mps',
       'closest_lateral_mps','closest_observed_acc_mps2','early_clear_m','early_timegap_s','early_peak_jerk',
       'first_overlap_s','route_curvature','first_displacement_m')
