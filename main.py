from utils import read_video, save_video
from trackers import PlayerTracker, BallTracker
from court_line_detector import CourtLineDetector
from config import config_main
from mini_court import MiniCourt
import cv2

def main():
    frames = read_video(config_main['input_video_path'])

    tracker = PlayerTracker(config_main['model_path'])
    ball_tracker = BallTracker(config_main['model_ball_path'])
    player_detections = tracker.detect_frames(frames, read_from_stubs = config_main['read_stubs'], stub_path =config_main['stub_path_player'])

    ball_detections = ball_tracker.detect_frames(frames, read_from_stubs = config_main['read_stubs'], stub_path =config_main['stub_path_ball'])

    ball_detections = ball_tracker.interpolation_ball_position(ball_detections)

    court_line_detector = CourtLineDetector(config_main['court_line_model'])
    court_keypoints = court_line_detector.predict(frames[0])

    player_detections = tracker.choose_and_filter_player(court_keypoints, player_detections)

    mini_court = MiniCourt(frames[0])

    player_mini_court_detections, ball_mini_court_detections = mini_court.convert_bbox_to_mini_court(player_detections, ball_detections, court_keypoints)

    output_video_frames = tracker.draw_bboxes(frames, player_detections)
    output_video_frames = tracker.draw_player_paths(output_video_frames, player_detections)
    output_video_frames = ball_tracker.draw_bboxes(output_video_frames, ball_detections)
    output_video_frames = ball_tracker.draw_ball_path(output_video_frames, ball_detections)
    output_video_frames = court_line_detector.draw_keypoints_on_video(output_video_frames, court_keypoints)

    output_video_frames = mini_court.draw_mini_court(output_video_frames)
    output_video_frames = mini_court.draw_player_trails_on_court(output_video_frames,player_mini_court_detections,trail_length=30)
    output_video_frames = mini_court.draw_ball_trail_on_court(output_video_frames,ball_mini_court_detections,trail_length=20)
    output_video_frames = mini_court.draw_points_on_court(output_video_frames, player_mini_court_detections)
    output_video_frames = mini_court.draw_points_on_court(output_video_frames, ball_mini_court_detections, (0,255,255))

    for i, frame in enumerate(output_video_frames, start=1):
        cv2.putText(frame, f"Frame: {i}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    save_video(output_video_frames, config_main['output_video_path'])

if __name__ == "__main__":
    main()
