config_main = {
    'read_stubs': True,
    'stub_path_player': 'tracker_stubs/player_detections.pkl',
    'stub_path_ball': 'tracker_stubs/ball_detections.pkl',
    'input_video_path': "input_video/input_video.mp4",
    'model_path': "yolo26x.pt",
    'model_ball_path': "models/last.pt",
    'court_line_model': "models/keypoints_model.pth",
    'output_video_path': "output_video/output_video.mp4"
}

config_constants = {
    'single_line_width': 8.23,
    'double_line_width': 10.97,
    'half_court_line_height': 11.48,
    'service_line_width': 6.4,
    'double_ally_diffrence': 1.37,
    'no_mans_land_height': 5.48,

    'player_1_height': 1.88,
    'player_2_height': 1.91,
}

config_mini_court = {
    'court_width': 350,
    'court_height': 600,
    'buffer': 50,
    'padding': 70
}

config_drawing = {
    'ball_radius': 5,
    'player_radius': 10,
    'player_thickness': 2,
    'ball_thickness': 2,
    'player_color': (0, 255, 0),
    'ball_color': (0, 255, 255),
}