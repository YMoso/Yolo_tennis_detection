import cv2
import numpy as np

from config import config_constants, config_mini_court
from utils import (
    convert_meters_to_pixel_distance,
    bottom_of_the_bbox,
    height_of_bbox,
    closest_keypoint_index,
    convert_pixel_distance_to_meters,
    measure_xy_distance,
)


class MiniCourt:
    def __init__(self, frame):
        self.drawing_court_width = config_mini_court["court_width"]
        self.drawing_court_height = config_mini_court["court_height"]
        self.buffer = config_mini_court["buffer"]
        self.padding_court = config_mini_court["padding"]

        self.homography = None
        self.ball_max_overshoot = 40

        self.background_box_position(frame)
        self.set_court()
        self.set_court_drawing_key_points()
        self.set_court_lines()

    def convert_meters_to_pixels(self, meters):
        return convert_meters_to_pixel_distance(
            meters,
            config_constants["double_line_width"],
            self.court_drawing_width
        )

    def set_court_lines(self):
        self.lines = [
            (0, 2),
            (4, 5),
            (6, 7),
            (1, 3),
            (0, 1),
            (8, 9),
            (12, 13),
            (10, 11),
            (2, 3)
        ]

    def set_court_drawing_key_points(self):
        keypoints = [0] * 28

        court_left = int(self.court_start_x)
        court_right = int(self.court_end_x)
        court_top = int(self.court_start_y)
        court_bottom = int(self.court_end_y)

        singles_margin = self.convert_meters_to_pixels(
            config_constants["double_ally_diffrence"]
        )

        no_mans_land = self.convert_meters_to_pixels(
            config_constants["no_mans_land_height"]
        )

        keypoints[0], keypoints[1] = court_left, court_top
        keypoints[2], keypoints[3] = court_right, court_top
        keypoints[4], keypoints[5] = court_left, court_bottom
        keypoints[6], keypoints[7] = court_right, court_bottom

        singles_left = court_left + singles_margin
        singles_right = court_right - singles_margin

        keypoints[8], keypoints[9] = singles_left, court_top
        keypoints[10], keypoints[11] = singles_left, court_bottom
        keypoints[12], keypoints[13] = singles_right, court_top
        keypoints[14], keypoints[15] = singles_right, court_bottom

        upper_service_y = court_top + no_mans_land
        lower_service_y = court_bottom - no_mans_land

        keypoints[16], keypoints[17] = singles_left, upper_service_y
        keypoints[18], keypoints[19] = singles_right, upper_service_y
        keypoints[20], keypoints[21] = singles_left, lower_service_y
        keypoints[22], keypoints[23] = singles_right, lower_service_y

        center_x = int((singles_left + singles_right) / 2)

        keypoints[24], keypoints[25] = center_x, upper_service_y
        keypoints[26], keypoints[27] = center_x, lower_service_y

        self.drawing_key_points = keypoints

    def set_court(self):
        self.court_start_x = self.start_x + self.padding_court
        self.court_start_y = self.start_y + self.padding_court
        self.court_end_x = self.end_x - self.padding_court
        self.court_end_y = self.end_y - self.padding_court
        self.court_drawing_width = self.court_end_x - self.court_start_x

    def background_box_position(self, frame):
        self.end_x = frame.shape[1] - self.buffer
        self.end_y = self.buffer + self.drawing_court_height
        self.start_x = self.end_x - self.drawing_court_width
        self.start_y = self.end_y - self.drawing_court_height

    def build_homography(self, original_keypoints):
        source_points = np.array([
            [original_keypoints[0], original_keypoints[1]],
            [original_keypoints[2], original_keypoints[3]],
            [original_keypoints[4], original_keypoints[5]],
            [original_keypoints[6], original_keypoints[7]],
        ], dtype=np.float32)

        target_points = np.array([
            [self.drawing_key_points[0], self.drawing_key_points[1]],
            [self.drawing_key_points[2], self.drawing_key_points[3]],
            [self.drawing_key_points[4], self.drawing_key_points[5]],
            [self.drawing_key_points[6], self.drawing_key_points[7]],
        ], dtype=np.float32)

        self.homography, _ = cv2.findHomography(source_points, target_points)

    def map_point_to_mini_court(self, point):
        if self.homography is None:
            return None

        point = np.array([[[float(point[0]), float(point[1])]]], dtype=np.float32)
        transformed_point = cv2.perspectiveTransform(point, self.homography)

        x = transformed_point[0][0][0]
        y = transformed_point[0][0][1]

        return x, y

    def clamp_ball_position(self, position):
        x, y = position

        if (
            x < self.court_start_x - self.ball_max_overshoot
            or x > self.court_end_x + self.ball_max_overshoot
            or y < self.court_start_y - self.ball_max_overshoot
            or y > self.court_end_y + self.ball_max_overshoot
        ):
            return None

        x = max(self.court_start_x, min(self.court_end_x, int(x)))
        y = max(self.court_start_y, min(self.court_end_y, int(y)))

        return x, y

    def get_ball_ground_position(self, ball_bbox):
        if ball_bbox is None or len(ball_bbox) < 4:
            return None

        x1, y1, x2, y2 = ball_bbox[:4]

        return int((x1 + x2) / 2), int(y2)

    def is_valid_ball_bbox(self, ball_bbox, min_size=4, max_size=80):
        if ball_bbox is None or len(ball_bbox) < 4:
            return False

        x1, y1, x2, y2 = ball_bbox[:4]
        width = abs(x2 - x1)
        height = abs(y2 - y1)

        if width < min_size or height < min_size:
            return False

        if width > max_size or height > max_size:
            return False

        return True

    def mini_court_coordinates(
        self,
        object_position,
        closest_keypoint,
        closest_keypoint_index,
        player_height_in_pixels,
        player_height_in_meters
    ):
        distance_from_keypoint_x_pixels, distance_from_keypoint_y_pixels = measure_xy_distance(
            object_position,
            closest_keypoint
        )

        distance_from_keypoint_x_meters = convert_pixel_distance_to_meters(
            distance_from_keypoint_x_pixels,
            player_height_in_meters,
            player_height_in_pixels
        )

        distance_from_keypoint_y_meters = convert_pixel_distance_to_meters(
            distance_from_keypoint_y_pixels,
            player_height_in_meters,
            player_height_in_pixels
        )

        mini_court_x_distance_pixels = self.convert_meters_to_pixels(
            distance_from_keypoint_x_meters
        )

        mini_court_y_distance_pixels = self.convert_meters_to_pixels(
            distance_from_keypoint_y_meters
        )

        closest_mini_court_keypoint = (
            self.drawing_key_points[closest_keypoint_index * 2],
            self.drawing_key_points[closest_keypoint_index * 2 + 1]
        )

        mini_court_player_position = (
            closest_mini_court_keypoint[0] + mini_court_x_distance_pixels,
            closest_mini_court_keypoint[1] + mini_court_y_distance_pixels
        )

        return mini_court_player_position

    def player_fallback_position(
        self,
        player_position,
        player_bbox_current,
        frame_num,
        player_id,
        player_bbox,
        player_heights,
        original_keypoints
    ):
        closest_keypoint_id = closest_keypoint_index(
            player_position,
            original_keypoints,
            [0, 2, 12, 13]
        )

        closest_keypoint = (
            original_keypoints[closest_keypoint_id * 2],
            original_keypoints[closest_keypoint_id * 2 + 1]
        )

        frame_min_id = max(0, frame_num - 20)
        frame_max_id = min(len(player_bbox), frame_num + 50)

        bbox_height = [
            height_of_bbox(player_bbox[i][player_id]["bbox"])
            for i in range(frame_min_id, frame_max_id)
            if player_id in player_bbox[i]
        ]

        max_player_height = (
            max(bbox_height)
            if len(bbox_height) > 0
            else height_of_bbox(player_bbox_current)
        )

        player_height_in_meters = player_heights.get(
            player_id,
            np.mean(list(player_heights.values()))
        )

        return self.mini_court_coordinates(
            player_position,
            closest_keypoint,
            closest_keypoint_id,
            max_player_height,
            player_height_in_meters
        )

    def convert_bbox_to_mini_court(self, player_bbox, ball_bbox, original_keypoints):
        self.build_homography(original_keypoints)

        player_heights = {
            1: config_constants["player_1_height"],
            2: config_constants["player_2_height"]
        }

        output_player_bbox = []
        output_ball_bbox = []

        last_valid_ball_position = None

        for frame_num, player_frame in enumerate(player_bbox):
            output_player_bbox_dict = {}

            for player_id, player_info in player_frame.items():
                player_bbox_current = player_info["bbox"]
                player_position = bottom_of_the_bbox(player_bbox_current)

                mini_court_player_position = self.map_point_to_mini_court(
                    player_position
                )

                if mini_court_player_position is None:
                    mini_court_player_position = self.player_fallback_position(
                        player_position,
                        player_bbox_current,
                        frame_num,
                        player_id,
                        player_bbox,
                        player_heights,
                        original_keypoints
                    )

                if mini_court_player_position is not None:
                    output_player_bbox_dict[player_id] = mini_court_player_position

            output_player_bbox.append(output_player_bbox_dict)

            output_ball_bbox_dict = {}

            if frame_num < len(ball_bbox) and 1 in ball_bbox[frame_num]:
                current_ball_bbox = ball_bbox[frame_num][1]

                if self.is_valid_ball_bbox(current_ball_bbox):
                    ball_position = self.get_ball_ground_position(current_ball_bbox)
                    mini_court_ball_position = self.map_point_to_mini_court(
                        ball_position
                    )

                    if mini_court_ball_position is not None:
                        mini_court_ball_position = self.clamp_ball_position(
                            mini_court_ball_position
                        )

                        if mini_court_ball_position is not None:
                            output_ball_bbox_dict[1] = mini_court_ball_position
                            last_valid_ball_position = mini_court_ball_position

            if 1 not in output_ball_bbox_dict and last_valid_ball_position is not None:
                output_ball_bbox_dict[1] = last_valid_ball_position

            output_ball_bbox.append(output_ball_bbox_dict)

        return output_player_bbox, output_ball_bbox

    def draw_court_keypoints(self, frame):
        for i in range(0, len(self.drawing_key_points), 2):
            x = int(self.drawing_key_points[i])
            y = int(self.drawing_key_points[i + 1])
            cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)

        return frame

    def draw_background_rectangle(self, frame):
        shapes = np.zeros_like(frame, np.uint8)

        cv2.rectangle(
            shapes,
            (self.start_x, self.start_y),
            (self.end_x, self.end_y),
            (156, 119, 94),
            cv2.FILLED
        )

        out = frame.copy()
        alpha = 0.3
        mask = shapes.astype(bool)

        out[mask] = cv2.addWeighted(frame, alpha, shapes, 1 - alpha, 0)[mask]

        return out

    def draw_outline(self, frame):
        cv2.rectangle(
            frame,
            (self.start_x, self.start_y),
            (self.end_x, self.end_y),
            (0, 0, 0),
            3
        )

        return frame

    def draw_lines(self, frame):
        alley_lines = {(4, 5), (6, 7)}

        for line in self.lines:
            start = (
                int(self.drawing_key_points[line[0] * 2]),
                int(self.drawing_key_points[line[0] * 2 + 1])
            )

            end = (
                int(self.drawing_key_points[line[1] * 2]),
                int(self.drawing_key_points[line[1] * 2 + 1])
            )

            thickness = 1 if line in alley_lines else 2

            cv2.line(frame, start, end, (255, 255, 255), thickness)

        return frame

    def draw_net(self, frame):
        net_y = int((self.drawing_key_points[1] + self.drawing_key_points[5]) / 2)

        start_point = (
            self.drawing_key_points[0],
            net_y
        )

        end_point = (
            self.drawing_key_points[2],
            net_y
        )

        cv2.line(frame, start_point, end_point, (93, 40, 40), 2)

        return frame

    def draw_mini_court(self, frames, draw_keypoints=False):
        output_frames = []

        for frame in frames:
            frame = self.draw_background_rectangle(frame)
            frame = self.draw_outline(frame)
            frame = self.draw_lines(frame)
            frame = self.draw_net(frame)

            if draw_keypoints:
                frame = self.draw_court_keypoints(frame)

            output_frames.append(frame)

        return output_frames

    def draw_points_on_court(self, frames, positions, color=(0, 255, 0)):
        for frame_num, frame in enumerate(frames):
            for _, position in positions[frame_num].items():
                cv2.circle(
                    frame,
                    (int(position[0]), int(position[1])),
                    5,
                    color,
                    -1
                )

        return frames

    def start_point_of_court(self):
        return self.court_start_x, self.court_start_y

    def width_of_court(self):
        return self.court_drawing_width

    def court_keypoints(self):
        return self.drawing_key_points

    def draw_player_trails_on_court(
            self,
            frames,
            player_positions,
            trail_length=30,
            max_missing_frames=10,
            colors=None
    ):
        player_paths = {}
        missing_counts = {}

        if colors is None:
            colors = {
                1: (0, 255, 0),
                2: (0, 255, 0)
            }

        for frame_num, frame in enumerate(frames):
            current_players = player_positions[frame_num]
            current_player_ids = set(current_players.keys())

            for player_id in list(player_paths.keys()):
                if player_id not in current_player_ids:
                    missing_counts[player_id] = missing_counts.get(player_id, 0) + 1

                    if missing_counts[player_id] > max_missing_frames:
                        player_paths.pop(player_id, None)
                        missing_counts.pop(player_id, None)
                else:
                    missing_counts[player_id] = 0

            for player_id, position in current_players.items():
                position = (int(position[0]), int(position[1]))

                if player_id not in player_paths:
                    player_paths[player_id] = []

                player_paths[player_id].append(position)
                player_paths[player_id] = player_paths[player_id][-trail_length:]

            for player_id, path in player_paths.items():
                if len(path) < 2:
                    continue

                color = colors.get(player_id, (0, 255, 0))

                for i in range(1, len(path)):
                    pt1 = (int(path[i - 1][0]), int(path[i - 1][1]))
                    pt2 = (int(path[i][0]), int(path[i][1]))

                    thickness = int(1 + 3 * (i / len(path)))

                    cv2.line(
                        frame,
                        pt1,
                        pt2,
                        color,
                        thickness,
                        cv2.LINE_AA
                    )

        return frames

    def draw_ball_trail_on_court(
            self,
            frames,
            ball_positions,
            trail_length=20,
            max_missing_frames=8,
            color=(0, 255, 255)
    ):
        ball_path = []
        missing_count = 0

        for frame_num, frame in enumerate(frames):
            frame_ball = ball_positions[frame_num]

            if 1 in frame_ball:
                position = frame_ball[1]
                position = (int(position[0]), int(position[1]))

                ball_path.append(position)
                ball_path = ball_path[-trail_length:]
                missing_count = 0
            else:
                missing_count += 1

                if missing_count > max_missing_frames:
                    ball_path = []

            if len(ball_path) < 2:
                continue

            for i in range(1, len(ball_path)):
                pt1 = (int(ball_path[i - 1][0]), int(ball_path[i - 1][1]))
                pt2 = (int(ball_path[i][0]), int(ball_path[i][1]))

                thickness = int(1 + 3 * (i / len(ball_path)))

                cv2.line(
                    frame,
                    pt1,
                    pt2,
                    color,
                    thickness,
                    cv2.LINE_AA
                )

            cv2.circle(
                frame,
                ball_path[-1],
                4,
                color,
                -1,
                cv2.LINE_AA
            )

        return frames