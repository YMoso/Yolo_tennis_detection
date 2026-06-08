from ultralytics import YOLO
import cv2
import pickle
import pandas as pd
from config import config_drawing
from utils import centre_of_bbox


class BallTracker:
    def __init__(self, model_path: str):
        self.model = YOLO(model_path)

    def convert_to_dataframe(self, ball_positions):
        ball_positions = [x.get(1, []) for x in ball_positions]
        df_ball_positions = pd.DataFrame(ball_positions, columns=['x1', 'y1', 'x2', 'y2'])
        return df_ball_positions

    def interpolation_ball_position(self, ball_position):
        df_ball_positions = self.convert_to_dataframe(ball_position)
        df_ball_positions = df_ball_positions.interpolate(method="linear",  limit= 10)
        df_ball_positions = df_ball_positions.bfill()

        ball_position = [{1: bbox} for bbox in df_ball_positions.to_numpy().tolist()]

        return ball_position

    def ball_shot_frames(self, ball_positions):
        df_ball_positions = self.convert_to_dataframe(ball_positions)

        df_ball_positions['ball_hit'] = 0
        df_ball_positions['mid_y'] = (df_ball_positions['y1'] + df_ball_positions['y2']) / 2
        df_ball_positions['mid_y_rolling_mean'] = df_ball_positions['mid_y'].rolling(window=5, min_periods=1,center=False).mean()
        df_ball_positions['delta_y'] = df_ball_positions['mid_y_rolling_mean'].diff()
        minimum_change_frames_for_hit = 25
        for i in range(1, len(df_ball_positions) - int(minimum_change_frames_for_hit * 1.2)):
            negative_position_change = df_ball_positions['delta_y'].iloc[i] > 0 > df_ball_positions['delta_y'].iloc[
                i + 1]
            positive_position_change = df_ball_positions['delta_y'].iloc[i] < 0 < df_ball_positions['delta_y'].iloc[
                i + 1]

            if negative_position_change or positive_position_change:
                change_count = 0
                for change_frame in range(i + 1, i + int(minimum_change_frames_for_hit * 1.2) + 1):
                    negative_position_change_following_frame = df_ball_positions['delta_y'].iloc[i] > 0 > \
                                                               df_ball_positions['delta_y'].iloc[change_frame]
                    positive_position_change_following_frame = df_ball_positions['delta_y'].iloc[i] < 0 < \
                                                               df_ball_positions['delta_y'].iloc[change_frame]

                    if negative_position_change and negative_position_change_following_frame:
                        change_count += 1
                    elif positive_position_change and positive_position_change_following_frame:
                        change_count += 1

                if change_count > minimum_change_frames_for_hit - 1:
                    df_ball_positions.loc[i, 'ball_hit'] = 1

        frame_nums_with_ball_hits = df_ball_positions[df_ball_positions['ball_hit'] == 1].index.tolist()

        return frame_nums_with_ball_hits


    def detect_frames(self, frames, read_from_stubs = False, stub_path = None):
        ball_detections = []

        if read_from_stubs and stub_path is not None:
            with open(stub_path, 'rb') as f:
                ball_detections = pickle.load(f)
            return ball_detections

        for frame in frames:
            ball_dict = self.detect_frame(frame)
            ball_detections.append(ball_dict)

        if stub_path is not None:
            with open(stub_path, 'wb') as f:
                pickle.dump(ball_detections, f)

        return ball_detections


    def detect_frame(self, frame):
        results = self.model.predict(frame,conf=0.5)[0] # this persist is remembering the previous frame results
        ball_dict = {}

        for box in results.boxes:
            bbox = box.xyxy.tolist()[0]
            ball_dict[1] = bbox
        return ball_dict

    def draw_bboxes(self, video_frames, ball_detections):
        output_video_frames = []
        for frame, ball_dict in zip(video_frames, ball_detections):
            for track_id, ball_info in ball_dict.items():
                x1_centre, y1_centre = centre_of_bbox(ball_info)
                cv2.circle(frame, (x1_centre, y1_centre), config_drawing['ball_radius'], config_drawing['ball_color'], -1)
            output_video_frames.append(frame)

        return output_video_frames

    def draw_ball_path(self, video_frames, ball_detections, trail_length=20, max_missing_frames=8):
        output_video_frames = []

        ball_path = []
        missing_count = 0

        for frame, ball_dict in zip(video_frames, ball_detections):
            frame = frame.copy()

            if 1 in ball_dict:
                ball_bbox = ball_dict[1]
                ball_position = centre_of_bbox(ball_bbox)

                ball_position = (
                    int(ball_position[0]),
                    int(ball_position[1])
                )

                ball_path.append(ball_position)
                ball_path = ball_path[-trail_length:]
                missing_count = 0

            else:
                missing_count += 1

                if missing_count > max_missing_frames:
                    ball_path = []

            if len(ball_path) >= 2:
                for i in range(1, len(ball_path)):
                    pt1 = (
                        int(ball_path[i - 1][0]),
                        int(ball_path[i - 1][1])
                    )

                    pt2 = (
                        int(ball_path[i][0]),
                        int(ball_path[i][1])
                    )

                    thickness = int(1 + 4 * (i / len(ball_path)))

                    cv2.line(
                        frame,
                        pt1,
                        pt2,
                        (0, 255, 255),
                        thickness,
                        cv2.LINE_AA
                    )

                last_point = (
                    int(ball_path[-1][0]),
                    int(ball_path[-1][1])
                )

                cv2.circle(
                    frame,
                    last_point,
                    5,
                    (0, 255, 255),
                    -1,
                    cv2.LINE_AA
                )

            output_video_frames.append(frame)

        return output_video_frames


