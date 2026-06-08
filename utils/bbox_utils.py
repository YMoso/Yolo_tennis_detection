def centre_of_bbox(bbox):
    return int((bbox[0] + bbox[2]) / 2), int((bbox[1] + bbox[3]) / 2)

def measure_distance(p1, p2):
    return ((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2) ** 0.5

def bottom_of_the_bbox(bbox):
    x1, y1, x2, y2 = bbox
    return (int((x1 + x2) / 2), int(y2))

def closest_keypoint_index(point, keypoints, indices):
    closest_distance = float('inf')
    keypoint_index = indices[0]
    for keypoint_id in indices:
        keypoint = keypoints[keypoint_id*2], keypoints[keypoint_id*2+1]
        distance = abs(point[1] - keypoint[1])
        if distance < closest_distance:
            closest_distance = distance
            keypoint_index = keypoint_id

    return keypoint_index

def height_of_bbox(bbox):
    return bbox[3] - bbox[1]

def measure_xy_distance(p1, p2):
    return (abs(p1[0] - p2[0]),abs(p1[1] - p2[1]))