from ultralytics import YOLO
import cv2
import pickle
from utils import measure_distance, bottom_of_the_bbox


class PlayerTracker:
    def __init__(self, model_path: str):
        self.model = YOLO(model_path)

    def choose_and_filter_player(self, court_keypoints, player_detections):
        player_detection_first_detection = player_detections[0]
        chosen_player = self.choose_player(court_keypoints, player_detection_first_detection)
        filtered_player_detections = []

        for player_dict in player_detections:
            filtered_player_dict = {track_id: player_info for track_id, player_info in player_dict.items() if track_id in chosen_player}
            filtered_player_detections.append(filtered_player_dict)

        return filtered_player_detections


    def choose_player(self, court_keypoints, player_dict):
        court_x_points = court_keypoints[0::2]
        court_y_points = court_keypoints[1::2]

        court_min_x = min(court_x_points)
        court_max_x = max(court_x_points)
        court_min_y = min(court_y_points)
        court_max_y = max(court_y_points)

        margin_x = int((court_max_x - court_min_x) * 0.15)
        margin_y = int((court_max_y - court_min_y) * 0.20)

        candidates = []

        for track_id, player_info in player_dict.items():
            bbox = player_info["bbox"]
            foot_position = bottom_of_the_bbox(bbox)

            foot_x, foot_y = foot_position

            is_near_court = (
                    court_min_x - margin_x <= foot_x <= court_max_x + margin_x
                    and court_min_y - margin_y <= foot_y <= court_max_y + margin_y
            )

            if not is_near_court:
                continue

            bbox_width = bbox[2] - bbox[0]
            bbox_height = bbox[3] - bbox[1]
            bbox_area = bbox_width * bbox_height
            confidence = player_info.get("conf", 0)

            score = bbox_area * confidence

            candidates.append((track_id, score))

        candidates.sort(key=lambda x: x[1], reverse=True)

        if len(candidates) >= 2:
            return [candidates[0][0], candidates[1][0]]

        distances = []

        for track_id, player_info in player_dict.items():
            bbox = player_info["bbox"]
            foot_position = bottom_of_the_bbox(bbox)

            min_distance = float("inf")

            for i in range(0, len(court_keypoints), 2):
                court_keypoint = (court_keypoints[i], court_keypoints[i + 1])
                distance = measure_distance(foot_position, court_keypoint)

                if distance < min_distance:
                    min_distance = distance

            distances.append((track_id, min_distance))

        distances.sort(key=lambda x: x[1])

        return [distances[0][0], distances[1][0]]






    def detect_frames(self, frames, read_from_stubs = False, stub_path = None):
        player_detections = []

        if read_from_stubs and stub_path is not None:
            with open(stub_path, 'rb') as f:
                player_detections = pickle.load(f)
            return player_detections

        for frame in frames:
            player_dict = self.detect_frame(frame)
            player_detections.append(player_dict)

        if stub_path is not None:
            with open(stub_path, 'wb') as f:
                pickle.dump(player_detections, f)

        return player_detections


    def detect_frame(self, frame):
        results = self.model.track(frame, persist=True)[0] # this persist is remembering the previous frame results

        id_name_dict = results.names # names: {0: 'tennis ball'}

        player_dict = {}

        for box in results.boxes:
            track_id = int(box.id.tolist()[0]) #its from cls: tensor([0.]) --> id: int
            bbox = box.xyxy.tolist()[0] #the same story here as above
            conf = float(box.conf.item())
            object_cls_id = box.cls.tolist()[0] # so this is an id of the object class
            object_cls_name = id_name_dict[object_cls_id] # so this is a name of the object class

            '''so object_cls_id is an id of the object class and object_cls_name is a name of the object class
            so for example {0: 'tennis ball'}} so object_cls_id = 0 and object_cls_name = 'tennis ball' '''

            if object_cls_name == 'person':
                player_dict[track_id] = {
                    'bbox': bbox,
                    'conf': conf,
                    'cls_id': object_cls_id, # i am not sure if it is needed
                    'cls_name': object_cls_name
                } # so we put into a dict the track_id and the result (xyxy)

        return player_dict

    def draw_bboxes(self, video_frames, player_detections):
        output_video_frames = []
        for frame, player_dict in zip(video_frames, player_detections):
            for track_id, player_info in player_dict.items():
                bbox = player_info['bbox']
                cv2.putText(frame, "Player", (int(bbox[0]), int(bbox[1]) -10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            output_video_frames.append(frame)

        return output_video_frames

    def draw_player_paths(self, video_frames, player_detections, trail_length=60):
        output_video_frames = []

        player_paths = {}

        for frame_num, frame in enumerate(video_frames):
            frame = frame.copy()
            player_dict = player_detections[frame_num]

            for track_id, player_info in player_dict.items():
                bbox = player_info["bbox"]
                position = bottom_of_the_bbox(bbox)

                if track_id not in player_paths:
                    player_paths[track_id] = []

                player_paths[track_id].append(position)

                if len(player_paths[track_id]) > trail_length:
                    player_paths[track_id] = player_paths[track_id][-trail_length:]

            for track_id, path in player_paths.items():
                if len(path) < 2:
                    continue

                for i in range(1, len(path)):
                    thickness = int(1 + 4 * (i / len(path)))

                    cv2.line(
                        frame,
                        path[i - 1],
                        path[i],
                        (0, 255, 0),
                        thickness,
                        cv2.LINE_AA
                    )

                last_point = path[-1]

                cv2.circle(
                    frame,
                    last_point,
                    6,
                    (0, 255, 0),
                    -1,
                    cv2.LINE_AA
                )

            output_video_frames.append(frame)

        return output_video_frames


