"""
How each stage tab's settings are split into drop-down menus:

    stage -> [(menu, [(category, [field keys])])]

Menus and categories are shown in this order, closed until clicked. A menu
with one category titled None shows its fields directly. Every field is
listed exactly once (gui/tests/test_config_tab.py checks it); a field missing
here still appears in the form, in a last menu called "Other".
"""

from __future__ import annotations


def _k(prefix: str, names: str) -> list[str]:
    return [prefix + n for n in names.split()]


FORM_MENUS: dict[str, list[tuple[str, list[tuple[str | None, list[str]]]]]] = {
    'detection': [
        ('Colours', [
            ('Flake colour', _k('', 'color_mode rgb_range hsv_range extra_rgb_ranges extra_hsv_ranges '
                                    'color_fraction_mode min_color_fraction')),
            ('Substrate colour', _k('', 'substrate_color_mode substrate_hsv_range substrate_rgb_range')),
            ('Grid markers', _k('', 'marker_removal_enabled marker_color_mode marker_rgb_range marker_hsv_range '
                                    'marker_bright_threshold marker_dilation_px')),
            ('Preprocessing', _k('', 'blur_kernel_size closing_kernel_size')),
        ]),
        ('Size and shape', [
            ('Size', _k('', 'min_flake_area max_flake_area large_flake_alert_area')),
            ('Shape', _k('', 'min_solidity min_solidity_strict solidity_relief_area_lo solidity_relief_area_hi '
                             'reject_border_touching')),
        ]),
        ('Scoring', [
            ('Final score', _k('', 'min_final_score color_fraction_weight texture_score_weight '
                                   'isolation_score_weight top_n')),
            ('Texture', _k('', 'max_laplacian_var max_intensity_std laplacian_weight std_weight contour_erosion_px')),
            ('Isolation', _k('', 'max_neighbor_coverage neighborhood_factor')),
        ]),
        ('Dark spots', [
            (None, _k('', 'dark_spot_enabled dark_spot_brightness_max dark_spot_min_area dark_spot_max_area')),
        ]),
        ('Review', [(None, ['interactive_review'])]),
    ],
    'grid': [
        ('General', [
            ('Files', _k('', 'template_cif_path detection_config_path flake_detection_output_dir')),
            ('Placement and review', _k('', 'place_images_without_flakes interactive_alignment draw_marker_centers')),
        ]),
        ('Chip grid', [
            (None, _k('', 'grid_origin_um grid_column_step_um grid_row_step_um grid_pitch_um '
                          'placement_x_offset_um placement_y_offset_um')),
        ]),
        ('Marker detection', [
            ('Marker template', _k('', 'marker_template_path marker_template_center_px')),
            ('Search methods', _k('', 'crosshair_use_arm_triangulation crosshair_use_substrate_mask '
                                      'crosshair_use_otsu_mask non_substrate_mask_open_px '
                                      'marker_search_top_fraction')),
            ('Matching thresholds', _k('', 'crosshair_whole_match_threshold crosshair_score_gap_min '
                                           'crosshair_nms_radius_px crosshair_core_min_area '
                                           'crosshair_core_max_area crosshair_core_min_extent '
                                           'crosshair_arm_min_fraction crosshair_arm_min_count')),
            ('Marker pair checks', _k('', 'marker_max_separation_px marker_min_separation_px '
                                          'max_marker_row_skew_ratio')),
            ('Position refinement', _k('', 'marker_refine_enabled marker_refine_mode marker_refine_half_px '
                                           'marker_refine_top_v_colors_n marker_refine_min_area '
                                           'marker_refine_max_area marker_refine_min_extent '
                                           'marker_refine_max_aspect')),
        ]),
        ('Channel model', [
            ('Model', _k('', 'channels_model_onnx_path channels_model_threshold channels_n_clusters '
                             'channels_cluster_median_win channels_cache_dir')),
            ('Patch limit', _k('', 'channels_max_patches channels_patch_min_px')),
            ('Keep detected flakes', _k('', 'channels_keep_detected_flakes channels_keep_flake_min_fraction '
                                            'channels_keep_flake_min_enrichment')),
        ]),
        ('Polygon export', [
            ('Outlines', _k('', 'polygon_simplify_px gds_min_area min_flake_score closing_kernel_size max_vertex_n')),
            ('Layer colours', _k('', 'flake_layer_palette palette_quantize_step')),
        ]),
    ],
    'contacts': [
        ('General', [
            ('Devices to place', _k('', 'num_halls_to_try num_rings_to_try num_jjs_to_try')),
            ('Flake requirements', _k('', 'min_flake_score min_flake_length_for_hall min_flake_width_for_hall')),
            ('Layers (Hall bars and rings)', _k('', 'layer_cut layer_internal layer_external')),
            ('Chip border', ['chip_border_margin_um']),
            ('Folders', _k('', 'grid_preperation_output_dir output_dir')),
        ]),
        ('Little-Parks rings', [
            ('Ring sizes', _k('ring.', 'inner_ring_min inner_ring_max inner_ring_step outer_ring_min '
                                       'outer_ring_max outer_ring_step')),
            ('Cut mask arms', _k('ring.', 'arm_width finger_width distance_between_arms '
                                          'arm_protrusion_beyond_blocking')),
            ('Voltage contacts', _k('ring.', 'voltage_min_width_in_blocking_rect voltage_grow_cap '
                                             'voltage_taper_factor voltage_stackout '
                                             'voltage_stackout_connecting_side voltage_min_distance_from_mask')),
            ('Current contacts', _k('ring.', 'current_min_length_in_blocking_rect current_grow_cap '
                                             'current_min_stackout current_min_distance_from_voltage')),
            ('Pads and work area', _k('ring.', 'external_pad_width external_pad_height num_current_pads '
                                               'num_voltage_pads min_pad_spacing min_parallel_voltage_pad_spacing '
                                               'work_area')),
            ('Pad arms and arrows', _k('ring.', 'current_arm_start_width voltage_arm_start_width '
                                                'arrow_base arrow_height')),
        ]),
        ('Hall bars', [
            ('Hall bar size', _k('hall.', 'inner_rect_width_margin inner_rect_length_margin '
                                          'min_length_to_width_ratio')),
            ('Contacts', _k('hall.', 'contacts_area_margin contact_end_setback voltage_width voltage_taper_factor '
                                     'voltage_side_bend_angle_deg min_voltage_distance mask_voltage_gap')),
            ('Pads and work area', _k('hall.', 'external_pad_width external_pad_height num_current_pads '
                                               'num_voltage_pads min_pad_spacing min_parallel_voltage_pad_spacing '
                                               'work_area')),
            ('Pad arms', _k('hall.', 'current_arm_start_width voltage_arm_start_width')),
        ]),
        ('Josephson junctions (JJ)', [
            ('Design and direction', _k('jj.', 'design direction')),
            ('Layers', _k('jj.', 'layer_jj_contact layer_current_contact layer_voltage_contact '
                                 'layer_current_voltage layer_jj_traces layer_jj_pads trace_pad_overlap')),
            ('Junction', _k('jj.', 'jj_length jj_length_max jj_width jj_end_at jj_taper_length '
                                   'min_jj_voltage_distance min_jj_side_distance current_jj_area_ratio_min')),
            ('Neck and funnel', _k('jj.', 'narrow_neck_length narrow_neck_width wide_neck_taper_length '
                                          'wide_neck_width wide_neck_length funnel_length funnel_width')),
            ('T-junction', _k('jj.', 't_entry_length t_entry_width t_taper_length t_taper_width '
                                     't_exit_length t_exit_width')),
            ('Voltage contact', _k('jj.', 'voltage_width min_voltage_current_distance voltage_trace_width '
                                          'voltage_trace_length voltage_trace_end_offset d1_voltage_out_jj_side '
                                          'd1_voltage_out_no_jj_side d1_voltage_trace_offset '
                                          'd1_voltage_connector_offsets d2_voltage_out_trace_side '
                                          'd2_voltage_out_no_trace_side d2_voltage_trace_offset '
                                          'd2_voltage_connector_offset')),
            ('Current contact', _k('jj.', 'current_width current_overlap d1_current_out_jj_side '
                                          'd1_current_out_no_jj_side d1_current_trace_offset d2_current_out')),
            ('Contact growth', _k('jj.', 'contact_growth_min contact_growth_max d1_reference_long_side '
                                         'd2_reference_long_side')),
            ('Pads and device area', _k('jj.', 'pad_size pad_spacing pad_shift_steps device_area '
                                               'min_device_spacing')),
            ('Traces to pads', _k('jj.', 'trace_base_width trace_base_positions min_trace_angle_deg min_net_gap')),
        ]),
        ('Placement search', [
            ('Strategy', _k('search.', 'strategy objective flake_order option_order tie_break_by_score max_steps')),
            ('Weights and distance', _k('search.', 'jj_weight hall_weight count_weight score_weight '
                                                   'distance_penalty_max ring_distance_levels')),
        ]),
    ],
}


def menus_for(stage: str, keys: list[str]) -> list[tuple[str, list[tuple[str | None, list[str]]]]]:
    """The stage's menus holding exactly `keys`; unlisted ones go to "Other"."""
    menus = [(menu, [(cat, [k for k in ks if k in keys]) for cat, ks in cats])
             for menu, cats in FORM_MENUS.get(stage, [])]
    listed = {k for _, cats in menus for _, ks in cats for k in ks}
    rest = [k for k in keys if k not in listed]
    if rest:
        menus.append(('Other', [(None, rest)]))
    return menus
