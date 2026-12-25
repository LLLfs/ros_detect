# Extracted from The Zhou Lab's v1.15 notebooks. See Wheat_FHB_analytic_platform-1.15/LICENSE.
import os, numpy as np, cv2
from skimage import measure,morphology,exposure,filters,color,img_as_ubyte
from skimage.io import imread
from skimage.draw import polygon,line
from skimage.measure import label,regionprops
from skimage.morphology import square,disk,closing,opening,erosion,binary_dilation,remove_small_objects
from scipy.spatial.distance import euclidean,cdist

def red_tags_extracted(image_path):
   # 1. Load image and convert color space
    # cv2.imread loads as BGR by default; convert to HSV for robust color segmentation.
    image = cv2.imread(image_path)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # 2. Threshold HSV to isolate red hues
    # In agronomic imaging, red tags or markers often identify individual plants or plots.
    # Define lower/upper HSV bounds for red; note that red straddles the 0°/180° boundary in HSV.
    lower_red = np.array([0, 145, 100])
    upper_red = np.array([10, 255, 255])
    mask = cv2.inRange(hsv, lower_red, upper_red)

    # 3. Apply mask to extract red regions for visualization
    # Bitwise AND retains only pixels within the red HSV range.
    red_extracted = cv2.bitwise_and(image, image, mask=mask)

    # 4. Morphological cleanup of the binary mask
    # 4a. Label connected components in the raw mask
    labels = measure.label(mask)

    # 4b. Remove small spurious detections (e.g., noise, leaf blemishes)
    #    min_size set to 1% of image width in pixels
    min_size = 0.01 * image.shape[1]
    cleaned_mask = morphology.remove_small_objects(labels, min_size=min_size)

    # 4c. Convert to boolean mask and dilate to merge close regions
    cleaned_mask = cleaned_mask > 0
    selem = np.ones((10, 10), dtype=np.uint8)  # structuring element for dilation
    dilated_mask = binary_dilation(cleaned_mask, selem)

    # 5. Extract bounding boxes from cleaned mask
    final_labels = measure.label(dilated_mask)
    bbox_set = []
    for region in measure.regionprops(final_labels):
        # region.bbox returns (min_row, min_col, max_row, max_col)
        minr, minc, maxr, maxc = region.bbox
        # Convert to (x1, y1, x2, y2) for consistency with OpenCV drawing
        bbox_set.append([minc, minr, maxc, maxr])

    # 6. Filter out boxes that are too close to one another
    # Prevent duplicate detections of the same tag by enforcing a minimum distance
    threshold_distance = 0.02 * image.shape[1]  # 2% of image width
    bbox_red_sets = []
    for i, bbox1 in enumerate(bbox_set):
        keep = True
        for bbox2 in bbox_set[i+1:]:
            # Euclidean distance between top-left corners
            dist = np.linalg.norm(np.array(bbox1[:2]) - np.array(bbox2[:2]))
            if dist < threshold_distance:
                keep = False
                break
        if keep:
            bbox_red_sets.append(bbox1)

    # 7. Draw bounding boxes on a copy of the original image
    image_display = image.copy()
    for x1, y1, x2, y2 in bbox_red_sets:
        # Green boxes highlight detected red tags for quick visual QC
        cv2.rectangle(image_display, (x1, y1), (x2, y2), (0, 255, 0), 2)

    return bbox_red_sets, image_display

def classification_sipke(image_path, results):
    # 1. Load original image as an RGB NumPy array
    original_image = imread(image_path)

    # 2. Extract class name mapping and detected boxes from the first result
    names = results[0].names
    boxes = results[0].boxes
    # 3. Count occurrences of each detected class
    class_counts = {}
    for box in boxes:
        # Retrieve the predicted class ID as an integer
        cls_id = int(box.cls.cpu().numpy()[0])
        class_name = names.get(cls_id)
        if class_name:
            # Increment count for this class
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
    # 4. Specifically extract counts for "scab" and "spike"
    Scab = class_counts.get("scab", 0)
    Spike = class_counts.get("spike", 0)
    Spikes = Scab + Spike  # total symptom instances detected

    # 5. Retrieve raw bounding box coordinates and labels
    #    xyxy format: [x1, y1, x2, y2] for each box
    label_site = boxes.xyxy.tolist()
    labels = [int(i) for i in boxes.cls.tolist()]
    # Pair each box with its class label
    label_site_spike_sets = list(zip(label_site, labels))

    # 6. Generate a combined segmentation mask over all detected instances
    #    and apply it to the original image to isolate symptomatic regions
    image_spike_masks = np.zeros_like(original_image)  # initialize output image
    for result in results:
        # result.masks.xy is a list of polygons for each detected instance
        for poly_coords in result.masks.xy:
            # Ensure the polygon has at least 3 vertices
            if len(poly_coords) >= 3:
                # poly_coords is an (N,2) array of (x, y) points
                rr, cc = polygon(poly_coords[:, 1], poly_coords[:, 0],
                                 shape=original_image.shape)
                # Copy the original pixel values into the mask region
                image_spike_masks[rr, cc, :] = original_image[rr, cc, :]

    return Spikes, Scab, label_site_spike_sets, image_spike_masks

def Coordinate_filtering(label_site_spike_sets, bbox_red_sets, number):
    # 1. Initialize list to store final tag–spike pairings
    paired_coordinates = []
    # 2. Ensure 'number' is an integer for distance-based selection
    number = int(number)

    # 3. Iterate over each red tag bounding box
    for red_bbox in bbox_red_sets:
        # 3a. If there are fewer detections than requested, stop pairing
        if len(label_site_spike_sets) < number:
            break

        # 3b. Compute the geometric center of the red tag bbox: (x_center, y_center)
        red_center = [
            (red_bbox[0] + red_bbox[2]) / 2,  # x_center = (x1 + x2) / 2
            (red_bbox[1] + red_bbox[3]) / 2   # y_center = (y1 + y2) / 2
        ]

        # 4. Compute distances from this red tag to all symptom detections
        distances = []
        for label_bbox, label in label_site_spike_sets:
            # 4a. Compute the center of the symptom bbox
            label_center = [
                (label_bbox[0] + label_bbox[2]) / 2,
                (label_bbox[1] + label_bbox[3]) / 2
            ]
            # 4b. Euclidean distance between centers
            dist = euclidean(red_center, label_center)
            distances.append((dist, label_bbox, label_center, label))

        # 5. Sort detections by ascending distance and pick the N closest
        distances.sort(key=lambda x: x[0])
        closest = distances[:number]

        # 6. Assign each closest detection to the current red tag if not already paired
        for _, label_bbox, _, label in closest:
            if (label_bbox, label) not in paired_coordinates:
                paired_coordinates.append((label_bbox, label))

    # 7. Return the list of paired (bbox, class_id) tuples
    return paired_coordinates

def disease_spikes_mask_WFD(image, results):
    # Container for processed ROI images
    roi_image_masks_WFD = []

    # Retrieve all detected bounding boxes and mask objects
    boxes = results[0].boxes
    masks = results[0].masks

    # Iterate through each detection (box, mask pair)
    for box, mask in zip(boxes, masks):
        # 1. Only process class 0 (green areas marking regions of interest)
        cls_id = int(box.cls.cpu().numpy()[0])
        if cls_id != 0:
            continue

        # 2. Extract and sanitize bounding box coordinates
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
        x1, y1 = max(0, x1), max(0, y1)
        x2 = min(image.shape[1], x2)
        y2 = min(image.shape[0], y2)

        # 3. Crop the ROI images from the original image
        roi = image[y1:y2, x1:x2]
        # Convert to 8‑bit unsigned integers for consistent processing
        roi = img_as_ubyte(roi)

        # 4. Convert to grayscale and binarize
        #    Here, any non‑zero pixel becomes foreground
        gray = color.rgb2gray(roi)
        binary = gray > 0

        # 5. Label connected components in the binary ROI
        labeled = label(binary)
        regions = regionprops(labeled)

        if regions:
            # 6. Select the largest connected component by area
            largest = max(regions, key=lambda r: r.area)
            mask_largest = (labeled == largest.label)

            # 7. Create an output image containing only the largest component
            filtered = np.zeros_like(roi)
            filtered[mask_largest] = roi[mask_largest]
            roi_image_masks_WFD.append(filtered)
        else:
            # 8. If no components found, fall back to the unfiltered ROI
            roi_image_masks_WFD.append(roi)

    return roi_image_masks_WFD

def spike_mask_acquisition(paired_coordinates, image_spike_masks, image_path):
    # List to collect cropped images of diseased spikes
    image_scab = []
    # List to collect coordinates of crops labeled as diseased
    disease_spike = []
    # If no pairings exist, proportion is zero and no crops to process
    if not paired_coordinates:
        Pct_of_diseased_spikes_region = 0.0
        return [], Pct_of_diseased_spikes_region

    # Load the original image for coordinate bounds checking
    original_image = imread(image_path)

    # Iterate through each red‐tag/spike pairing
    for bbox_pair, label_id in paired_coordinates:
        # Parse and clamp bounding box coordinates to image dimensions
        x1, y1, x2, y2 = map(int, map(float, bbox_pair[:4]))
        y1 = max(0, y1)
        y2 = min(original_image.shape[0], y2)
        x1 = max(0, x1)
        x2 = min(original_image.shape[1], x2)

        # Crop the corresponding region from the precomputed spike mask image
        roi_masked = image_spike_masks[y1:y2, x1:x2]
        # Ensure 8‐bit format for subsequent processing
        roi_masked = img_as_ubyte(roi_masked)

        # Convert to grayscale and binarize: nonzero pixels indicate masked spike area
        gray = color.rgb2gray(roi_masked)
        binary = gray > 0

        # Label connected components to isolate contiguous diseased tissue
        labeled = label(binary)
        regions = regionprops(labeled)

        if regions:
            # Retain only the largest connected component (dominant diseased region)
            largest = max(regions, key=lambda r: r.area)
            mask_largest = (labeled == largest.label)

            # Build an output crop showing only that region
            filtered = np.zeros_like(roi_masked)
            filtered[mask_largest] = roi_masked[mask_largest]
            image_scab.append(filtered)
        else:
            # Fallback: if no region found, keep the raw masked crop
            image_scab.append(roi_masked)

        # Record this bbox as diseased if its label_id == 0
        if label_id == 0:
            disease_spike.append(bbox_pair)

    # Compute fraction of pairings labeled as diseased
    Pct_of_diseased_spikes_region = len(disease_spike) / len(paired_coordinates)

    return image_scab, Pct_of_diseased_spikes_region

def calculate_percentage_area_AExG(image):
    # 1. Initial binary mask: identify any non-black pixels in the grayscale image
    gray = color.rgb2gray(image)
    binary_initial = gray > 0

    # 2. Morphological erosion to remove boundary artifacts
    #    Use a structuring element radius equal to 5% of the smaller image dimension
    h, w = binary_initial.shape
    radius = int(min(h, w) * 0.05)
    if radius > 0:
        binary_eroded = erosion(binary_initial, disk(radius))
    else:
        binary_eroded = binary_initial

    # 3. Label connected components and select the largest as the primary spike region
    labeled_spikes = measure.label(binary_eroded)
    spike_props = measure.regionprops(labeled_spikes)
    if not spike_props:
        return 0.0, None, None

    # Find and mask the largest connected component
    largest_spike = max(spike_props, key=lambda p: p.area)
    spike_mask = (labeled_spikes == largest_spike.label)

    # 4. Compute the Excess Green (ExG) index within the primary spike region
    #    ExG = 2*G - R - B highlights vegetation relative to other colors
    masked_rgb = image.copy()
    masked_rgb[~spike_mask] = 0  # zero out pixels outside the spike region
    R = masked_rgb[:, :, 0].astype(float)
    G = masked_rgb[:, :, 1].astype(float)
    B = masked_rgb[:, :, 2].astype(float)
    ExG = 2 * G - R - B

    # 5. Normalize ExG to [0, 1] for thresholding
    ExG_norm = exposure.rescale_intensity(ExG, in_range=(-255, 255), out_range=(0, 1))

    # 6. Segment green vegetation using a fixed threshold (tunable)
    #    Here, 0.6 is chosen empirically; adjust as needed for lighting conditions
    thresh = 0.6
    green_mask = ExG_norm > thresh

    # 7. Remove small spurious regions (noise) smaller than 1% of image area
    min_region_size = int(h * w * 0.01)
    green_mask = remove_small_objects(green_mask, min_size=min_region_size)

    # 8. Identify non-green (scab/diseased) areas within the primary spike region
    non_green_mask = spike_mask & ~green_mask
    non_green_mask = remove_small_objects(non_green_mask, min_size=min_region_size)

    # 9. Label non-green components and select the largest as the scab region
    labeled_non_green = measure.label(non_green_mask)
    non_green_props = measure.regionprops(labeled_non_green)
    if not non_green_props:
        return 0.0, None, spike_mask

    largest_scab = max(non_green_props, key=lambda p: p.area)
    scab_mask = (labeled_non_green == largest_scab.label)

    # 10. Compute area ratio: scab area / total spike area
    spike_area = spike_mask.sum()
    scab_area = scab_mask.sum()
    scab_area_ratio = scab_area / spike_area if spike_area > 0 else 0.0

    return scab_area_ratio, scab_mask, spike_mask

def adjust_line_position(rr, cc, max_region_polygon_on_opened):

    # If less than 80% of the line lies within the target region, reposition the line.
    if np.sum(max_region_polygon_on_opened[rr, cc] == 1) < len(rr) * 0.8:
        # Calculate the centroid of the target region.
        center_y, center_x = np.mean(np.argwhere(max_region_polygon_on_opened == 1), axis=0)

        # Compute the shift needed to move the line's center towards the region's centroid.
        line_y_shift = np.mean(rr) - center_y
        line_x_shift = np.mean(cc) - center_x

        # Apply the shift to the line's coordinates.
        rr_adjusted = rr - int(line_y_shift)
        cc_adjusted = cc - int(line_x_shift)

        # Ensure that the new coordinates remain within valid image boundaries.
        rr_adjusted = np.clip(rr_adjusted, 0, max_region_polygon_on_opened.shape[0] - 1)
        cc_adjusted = np.clip(cc_adjusted, 0, max_region_polygon_on_opened.shape[1] - 1)

        return rr_adjusted, cc_adjusted
    else:
        # If the overlap is sufficient, retain the original line coordinates.
        return rr, cc

def Calculate_the_length_percentage(binary_img, max_region_polygon_on_opened):

    # Return 0 if either input is invalid.
    if max_region_polygon_on_opened is None or binary_img is None:
        return 0

    # Label connected regions within the binary image.
    label_image = measure.label(binary_img)
    props = measure.regionprops(label_image)

    # Identify the largest region based on area.
    max_area_idx = np.argmax([prop.area for prop in props])
    coords = props[max_area_idx].coords

    # Extract characteristic boundary points in multiple directions.
    top_coords = coords[0]
    bottom_coords = coords[-1]
    left_bottom_coords = min(coords, key=lambda x: x[0] + x[1])
    right_top_coords = max(coords, key=lambda x: x[0] + x[1])
    left_top_coords = min(coords, key=lambda x: x[0] - x[1])
    right_bottom_coords = max(coords, key=lambda x: x[0] - x[1])

    # Calculate Euclidean distances between pairs of characteristic points.
    distances = [
        np.linalg.norm(np.array(top_coords) - np.array(bottom_coords)),
        np.linalg.norm(np.array(left_bottom_coords) - np.array(right_top_coords)),
        np.linalg.norm(np.array(left_top_coords) - np.array(right_bottom_coords))
    ]

    # Determine the direction along which the maximum length occurs.
    max_distance_idx = np.argmax(distances)
    rr, cc = None, None

    # Generate line coordinates corresponding to the maximum length direction.
    if max_distance_idx == 0:
        rr, cc = line(top_coords[0], top_coords[1], bottom_coords[0], bottom_coords[1])
    elif max_distance_idx == 1:
        rr, cc = line(left_bottom_coords[0], left_bottom_coords[1], right_top_coords[0], right_top_coords[1])
    else:
        rr, cc = line(left_top_coords[0], left_top_coords[1], right_bottom_coords[0], right_bottom_coords[1])

    # Refine the line's position to better align with the target region.
    rr_adjusted, cc_adjusted = adjust_line_position(rr, cc, max_region_polygon_on_opened)

    # Compute the proportion of the line that lies within the target region.
    total_line_length = len(rr)
    count_in_region = np.sum(max_region_polygon_on_opened[rr_adjusted, cc_adjusted] == 1)
    length_ratio = count_in_region / total_line_length if total_line_length != 0 else 0

    return length_ratio

def trait_output_red_tags(image_path, model):
    results = model.predict(image_path, conf=0.5, save=False, show=False, show_labels=False)
    # Extract bounding boxes of red tags (reference markers for diseased spikes)
    bbox_red_sets, image_display = red_tags_extracted(image_path)

    # Classify detected objects (spikes & scab regions)
    Spikes, Scab, label_site_spike_sets, image_spike_masks = classification_sipke(image_path, results)

    # FHB-related traits
    SxSpkPct_Plot = Scab / len(bbox_red_sets) if bbox_red_sets else 0.0

    # Perform spatial matching between detected spikes and red tags (coordinate pairing)
    paired_coordinates = Coordinate_filtering(label_site_spike_sets, bbox_red_sets, number=4)

    # Obtain binary masks of disease regions (WFD: Whole Field Detection)
    roi_image_masks_WFD = disease_spikes_mask_WFD(image_spike_masks, results)

    # Extract ROI images based on paired coordinates and spike masks
    image_scab, SxSpkPct_ROI = spike_mask_acquisition(paired_coordinates, image_spike_masks, image_path)

    # Initialize lists to store area and length ratios of diseased spikes detected by YOLOv8
    diseased_spike_image_Yolov8_Area_ratio, diseased_spike_image_Yolov8_Length_ratio = [], []

    AvgSxArea_Spk = AvgSxLen_Spk = 0.0
    if roi_image_masks_WFD:
        # Calculate area and length ratios for each diseased spike mask detected by YOLOv8
        for i in roi_image_masks_WFD:
            Area_ratio, max_region_polygon_on_opened, binary_img = calculate_percentage_area_AExG(i)
            Length_ratio = Calculate_the_length_percentage(binary_img, max_region_polygon_on_opened)
            diseased_spike_image_Yolov8_Area_ratio.append(Area_ratio)
            diseased_spike_image_Yolov8_Length_ratio.append(Length_ratio)

        # FHB-related traits
        AvgSxArea_Spk = np.mean(diseased_spike_image_Yolov8_Area_ratio)
        AvgSxLen_Spk = np.mean(diseased_spike_image_Yolov8_Length_ratio)

    # Initialize lists to store area and length ratios within the ROI (paired red tags)
    T_Area_ratio, T_Length_ratio = [], []

    # Calculate area and length ratios for scab regions extracted from ROI
    for i in image_scab:
        Area_ratio, max_region_polygon_on_opened, binary_img = calculate_percentage_area_AExG(i)
        Length_ratio = Calculate_the_length_percentage(binary_img, max_region_polygon_on_opened)
        T_Area_ratio.append(Area_ratio)
        T_Length_ratio.append(Length_ratio)

    # FHB-related traits
    CumSxArea_ROI = np.sum(T_Area_ratio)
    CumSxLen_ROI = np.sum(T_Length_ratio)

    # Return multiple phenotypic indicators and intermediate results
    return SxSpkPct_Plot, SxSpkPct_ROI, CumSxArea_ROI, AvgSxArea_Spk, CumSxLen_ROI, AvgSxLen_Spk, image_scab, results

def trait_output_without_red_tags(image_path, model):

    results = model.predict(image_path, conf=0.5, save=False, show=False, show_labels=False)

    # Spike & Scab classification based on detection results
    Spikes, Scab, label_site_spike_sets, image_spike_masks = classification_sipke(image_path, results)

    # Ratio of diseased spikes (scab/spike)
    SxSpkratio_Plot = Scab / Spikes if Spikes != 0 else 0  # Avoid divide by zero

    # Extract disease masks (ROI) of each detected spike
    roi_image_masks_WFD = disease_spikes_mask_WFD(image_spike_masks, results)

    # Initialize area and length ratio lists
    diseased_spike_image_Yolov8_Area_ratio, diseased_spike_image_Yolov8_Length_ratio = [], []

    AvgSxArea_Spk = AvgSxLen_Spk = 0.0
    if roi_image_masks_WFD:
        for mask in roi_image_masks_WFD:
            Area_ratio, max_region_polygon_on_opened, binary_img = calculate_percentage_area_AExG(mask)
            Length_ratio = Calculate_the_length_percentage(binary_img, max_region_polygon_on_opened)

            diseased_spike_image_Yolov8_Area_ratio.append(Area_ratio)
            diseased_spike_image_Yolov8_Length_ratio.append(Length_ratio)

        # Average values across all diseased spikes
        AvgSxArea_Spk = np.mean(diseased_spike_image_Yolov8_Area_ratio)
        AvgSxLen_Spk = np.mean(diseased_spike_image_Yolov8_Length_ratio)

        # Cumulative values across all diseased spikes
        CumSxArea_ROI = np.sum(diseased_spike_image_Yolov8_Area_ratio)
        CumSxLen_ROI = np.sum(diseased_spike_image_Yolov8_Length_ratio)
    else:
        AvgSxArea_Spk, AvgSxLen_Spk, CumSxArea_ROI, CumSxLen_ROI = 0, 0, 0, 0

    return SxSpkratio_Plot, CumSxArea_ROI, AvgSxArea_Spk, CumSxLen_ROI, AvgSxLen_Spk, roi_image_masks_WFD, results

def predict_disease_label(Area_value, Length_value, model_data):

    # Extract the standardized features (X_scaled), cluster labels, and the scaler used during training
    X_scaled, clusters, scaler = model_data['X_scaled'], model_data['clusters'], model_data['scaler']

    # Standardize the input data (CumSxArea_Region and CumSxLen_Region) to match the scale of the training data
    data = np.array([Area_value, Length_value]).reshape(1, -1)
    new_features_scaled = scaler.transform(data)

    # Calculate the Euclidean distance between the new data point and the existing scaled feature points
    # and find the closest cluster to the new data
    closest_cluster = np.argmin(cdist(new_features_scaled, X_scaled, metric='euclidean'))

    # Map the cluster number to a corresponding disease label (e.g., HR, MR, MS, HS)
    labels_map = {0: "HR", 3: "MR", 2: "MS", 1: "HS"}

    # Return the predicted disease label based on the closest cluster
    # If the cluster is not found in the labels map, return "Unknown"
    return labels_map.get(clusters[closest_cluster], "Unknown")
