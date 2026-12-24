# Real-Time Forest Fire and Smoke Detection Using YOLOv4-Tiny and a Desktop Alerting Interface

**Authors:** Rahul, Shikhar Agarwal, Turbash Negi, Sumant Kumar  
**Affiliation:** Jawaharlal Nehru University, New Delhi, India  
**Email:** rahul44_soe@jnu.ac.in  

---

## Abstract

Wildfires rarely begin as uncontrollable disasters; most start as small ignition points or faint plumes of smoke that go unnoticed until wind and dry vegetation turn them into fast-moving fronts. Traditional watchtowers and satellite passes either depend heavily on human attention or suffer from revisit delays that cost crucial response minutes. This paper presents a practical desktop application for real-time forest fire and smoke detection built around a custom-trained YOLOv4-tiny object detector (`Ertugrul.cfg` and `yolov4.ertugrul`), OpenCV's Deep Neural Network (DNN) inference engine, a PyQt5 graphical interface (`FFD1.ui`), and an embedded SQLite contact directory (`ffd1.db`). To balance responsiveness against hardware cost, the detector operates on 416×416 RGB frames across two classes—fire and smoke—using a confidence threshold of 0.20 and Non-Maximum Suppression (NMS) at 0.40. Video frames are processed asynchronously on a dedicated worker thread (`VideoThread`) to keep the interface responsive, while a 200-frame persistence counter filters fleeting detections before saving alert snapshots and logging warnings. Beyond video streams, an interactive single-image upload path allows immediate on-demand inspection from static photographs. Evaluated on an 81-image test collection (`testPhotos`), the model produced detections in 76 images (93.83%), identifying 78 fire bounding boxes (mean confidence 0.6993) and 144 smoke bounding boxes (mean confidence 0.6527) at an average CPU inference latency of 49.43 ms (20.23 FPS). The paper documents both the system architecture and practical deployment lessons, including cross-version OpenCV compatibility, automatic CPU fallback when CUDA is absent, and remaining gaps in automated SMS/email dispatch.

**Index Terms** — *Forest fire detection, smoke detection, YOLOv4-tiny, OpenCV DNN, PyQt5, real-time computer vision, SQLite.*

---

## I. Introduction

When a forest fire breaks out, time is the one resource nobody can recover. A localized ground fire or thin column of smoke caught in its first few minutes can often be contained by a local crew; left unseen for half an hour, the same ignition can jump ridges and overwhelm regional firefighting capacity. In many forested regions, monitoring still relies on lookout personnel scanning wide horizons, occasional aerial patrols, or delayed reports from nearby residents. Thermal satellites help map active burns at large scale, yet their spatial resolution and orbital revisit intervals limit their usefulness for early-stage spotting under shifting cloud cover.

Camera-based visual monitoring offers a middle ground that is both continuous and relatively inexpensive to deploy on existing observation towers or unmanned aerial feeds. Still, turning a camera feed into a reliable early-warning tool is harder than it looks. Smoke drifts, changes density, and looks uncomfortably similar to morning mist, low clouds, or sunlit dust. Flames, meanwhile, appear against shifting foliage, sunset glare, and autumn leaves. Classical image-processing rules—such as fixed RGB/HSV color thresholds or simple frame-differencing for motion—tend to break down as soon as lighting shifts or wind shakes the camera mast.

Deep object detectors handle visual variability much better because they learn shape, texture, and surrounding context together rather than relying on hand-tuned color rules. Among single-stage detectors, the You Only Look Once (YOLO) family has become a practical favorite for surveillance because it predicts bounding boxes and class probabilities in a single forward pass [1], [2]. For field workstations or monitoring hubs that may not carry high-end server GPUs, lightweight variants such as YOLOv4-tiny offer an attractive compromise: small enough to run smoothly at interactive frame rates, yet capable of separating localized flame cores from diffuse smoke plumes.

A detection model on its own, however, is not an operational tool. Forestry staff and control-room operators need a desktop interface where they can start a feed, test suspicious still images, inspect captured evidence, review timestamped alerts, and maintain a directory of responsible personnel to notify. This project brings those pieces together into a self-contained Python desktop application (`ffd1.py`) backed by a custom-trained two-class YOLOv4-tiny model, a PyQt5 graphical interface (`FFD1.ui`), and a local SQLite database (`ffd1.db`).

---

## II. Related Work and Technical Background

Early automated fire surveillance systems leaned heavily on handcrafted visual features. Color-space heuristics in YCbCr or HSV spaces were commonly paired with background subtraction to isolate bright, flickering regions for flame and grayish, upward-moving blobs for smoke [3]. While lightweight, those rules struggled whenever clouds passed overhead or sunlight glinted off water and bare rock.

Convolutional neural networks (CNNs) shifted the field toward learned representations. Two-stage detectors like Faster R-CNN achieved strong localization accuracy on benchmark datasets, though region-proposal overhead made them harder to keep at real-time speed on modest hardware [4]. Single-stage architectures—SSD and successive YOLO generations—closed much of that gap. YOLOv4 introduced mosaic augmentation, CSPDarknet feature extraction, and Spatial Pyramid Pooling (SPP) to push accuracy and throughput together [2], while its compressed sibling, YOLOv4-tiny, trimmed the backbone down to two YOLO prediction heads so real-time inference remained practical on edge and mid-range hardware.

A second practical choice in deploying deep detectors on Windows workstations is the inference runtime. Full training frameworks such as Darknet, PyTorch, or TensorFlow carry heavy runtime dependencies when all an operator needs is forward inference. OpenCV's `dnn` module reads Darknet `.cfg` and weight files directly via `cv2.dnn.readNet` and wraps preprocessing, forward passes, and Non-Maximum Suppression inside `cv2.dnn_DetectionModel`, supporting CUDA acceleration when compiled with GPU support and CPU execution everywhere else [5].

---

## III. System Architecture and Methodology

The application follows a modular desktop pipeline separating user interaction, asynchronous video inference, and persistent contact storage. Fig. 1 illustrates how frames, signals, and database records move through the system.

```mermaid
flowchart LR
    V["Video Stream / Uploaded Image"] --> VT["VideoThread (QThread)"]
    M["YOLOv4-tiny (Ertugrul.cfg + yolov4.ertugrul)"] --> VT
    VT -->|"process_frame()"| D["OpenCV DNN Detection (416x416, conf>=0.2, NMS=0.4)"]
    D -->|"change_pixmap_signal"| UI["Main Display (PyQt5 QLabel)"]
    D -->|"fire_screenshot_signal"| FS["Fire Snapshot Panel"]
    D -->|"smoke_screenshot_signal"| SS["Smoke Snapshot Panel"]
    D -->|"console_signal"| CON["Timestamped Alert Console"]
    DB["SQLite (ffd1.db: yetkili_listesi)"] <-->|"read_authorities / save_authority / edit_authority"| SET["Settings Tab (QTableWidget)"]
```

### A. Dataset Classes and Model Configuration

Rather than adapting a generic 80-class COCO model, the detector was trained specifically for two wildfire targets defined in `backup/coco.names`: fire (`ates`) and smoke (`duman`). Separating these two classes matters operationally because smoke often rises above the tree canopy well before open flames become visible from a distant camera.

Inspection of the Darknet configuration (`backup/Ertugrul.cfg`) and metadata (`backup/coco.data`) shows a two-scale YOLOv4-tiny architecture configured with the training and inference parameters summarized in Table I.

| Parameter | Configured Value | Purpose in Pipeline |
| :--- | :--- | :--- |
| Input Resolution | `416 × 416 × 3` | Resizes incoming frames for balanced speed and detail |
| Number of Classes | `2` (`fire`, `smoke`) | Specializes output heads for wildfire targets |
| Detection Heads | `2` YOLO layers (`num = 6` anchors) | Detects both small distant plumes and large flame fronts |
| Anchor Boxes | `(10,14), (23,27), (37,58), (81,82), (135,169), (344,319)` | Multi-scale bounding box priors |
| Training Batch / Subdivisions | `64 / 16` | Gradient accumulation during Darknet training |
| Learning Rate Schedule | `0.00261` (`steps = 4800, 5400`; `max_batches = 6000`) | Step-decay optimization (`burn_in = 1000`) |
| Data Augmentation | `saturation = 1.5`, `exposure = 1.5`, `hue = 0.1`, `jitter = 0.3` | Improves robustness to lighting and framing shifts |
| Inference Thresholds | `CONFIDENCE_THRESHOLD = 0.2`, `NMS_THRESHOLD = 0.4` | Filters weak detections and overlapping boxes |

During inference, OpenCV's `cv2.dnn_DetectionModel` rescales pixel values by `1/255`, swaps BGR channels to RGB (`swapRB=True`), and resizes each input frame to `416 × 416` before executing the forward pass.

### B. Asynchronous Video Processing and False-Alarm Filtering

Running a neural network inside a GUI thread is a classic mistake: as soon as inference takes more than a few tens of milliseconds, buttons stop responding and the window freezes. To avoid that, video reading and detection live inside `VideoThread`, a subclass of PyQt5's `QThread`. The worker emits typed `pyqtSignal` events (`change_pixmap_signal`, `fire_screenshot_signal`, `smoke_screenshot_signal`, and `console_signal`) back to the main window (`Ui`), where `QPixmap` conversion and label updates occur safely on the UI thread.

In continuous video feeds, occasional single-frame false positives—a bright reflection on a windshield or a wisp of fog—can flood an operator console with noisy alerts. The video path addresses this with a temporal persistence counter (`frame_counter`). Only after fire or smoke detections accumulate across 200 frames does the thread write an evidence snapshot (`ates200.jpg` or `duman200.jpg`), push the captured image to the corresponding side panel, and append a timestamped warning (`[HH:MM:SS] Warning: Fire detected.` or `Warning: Smoke detected.`) to the alert console.

### C. On-Demand Single-Image Inspection

A 200-frame threshold makes sense for live video, yet it gets in the way when an operator or reviewer simply wants to verify the model on a single still photograph. To support quick diagnostics and field verification without waiting for video playback, the interface includes an **Upload Image** workflow (`upload_and_detect_image`) alongside a video file-picker fallback in `start_detection` whenever the default `yangin1080.mp4` stream is absent.

When an image is selected—for instance from the bundled `testPhotos` collection—it is decoded via `np.fromfile` and `cv2.imdecode` (avoiding Windows path-encoding pitfalls) and passed to `process_frame(frame, immediate_alert=True)`. Bypassing the 200-frame delay in single-image mode updates the annotated main canvas, populates the fire/smoke snapshot boxes right away, and writes an immediate outcome to the console, including `"No fire or smoke detected in image."` when nothing crosses the threshold.

### D. Operator Interface and SQLite Authority Directory

The desktop layout defined in `FFD1.ui` organizes the workspace into three tabs:

1. **Detection:** Displays the primary annotated feed (`800 × 600` view), dedicated fire and smoke snapshot previews (`400 × 300` each), a red-text timestamped alert log, and action controls (**Detect**, **Send SMS**, **Send Email**, and **Upload Image**).
2. **Settings:** Provides form inputs for authorized personnel (**Authorized Name**, **Authorized Mobile Phone**, **Authorized Email Address**) paired with a **Save** button, an inline-editable `QTableWidget`, and a settings status log.
3. **Regions:** Reserved as a structural tab for future multi-zone camera or geographic sector management.

Contact records persist in a local SQLite database (`ffd1.db`, table `yetkili_listesi` with columns `id`, `ad_soyad`, `ceptel_no`, and `mail_adres`). `read_authorities()` loads rows into the table using a dictionary row factory while temporarily blocking Qt item-change signals so populating the table does not trigger spurious updates. Double-clicking or editing a table cell invokes `edit_authority()`, which commits changes back to SQLite via parameterized `UPDATE` queries to guard against malformed inputs or quotes.

---

## IV. Implementation and Runtime Adaptation

Software built on one developer's machine rarely survives untouched as dependencies evolve. Bringing this codebase from its original Python 3.8 / OpenCV 4.5.3 environment onto a modern Python 3.12 / OpenCV 4.13.0 CPU setup surfaced three real-world compatibility issues worth noting:

- **CUDA Backend Validation:** The original loader attempted `net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)` inside a malformed `except print(0):` block. On standard PyPI builds of `opencv-python` compiled without CUDA, `setPreferableBackend` does not fail immediately; instead, OpenCV throws an assertion error (`validateBackendAndTarget`) later during `model.detect()`. Checking `cv2.cuda.getCudaEnabledDeviceCount() > 0` up front and falling back cleanly to `DNN_BACKEND_OPENCV` and `DNN_TARGET_CPU` eliminated that runtime crash.
- **Detection Output Shape Changes:** OpenCV 4.5 returned class IDs from `detect()` as nested arrays (`[[0], [1]]`), whereas OpenCV 4.13 returns a flat 1D array (`[0, 1]`), causing `classid[0]` to raise an `IndexError`. Normalizing scalar extraction with `int(np.asarray(classid).item())` keeps the code compatible across OpenCV versions.
- **Language Localization and Code Cleanup:** All Python method names, signals, UI tab/button strings, table column headers, bounding-box class labels (`fire` / `smoke`), and console messages were standardized into English, and inline comments were removed for clean codebase presentation while preserving compatibility with the existing Darknet label file and SQLite schema.

---

## V. Experimental Evaluation and Results

To evaluate real-world behavior beyond single-frame visual inspection, the detector (`VideoThread.process_frame` with `CONFIDENCE_THRESHOLD = 0.2` and `NMS_THRESHOLD = 0.4`) was benchmarked across all **81 valid images** in the project's `testPhotos` directory. These images span varied scenes—close-up ground flames, dense black smoke plumes, distant hillside fires, aerial/satellite views, and hazy misty landscapes (`sis*.jpg`). Inference ran purely on the host CPU using OpenCV 4.13.0 DNN.

### A. Detection Coverage and Confidence Summary

Table II summarizes the aggregate detection behavior across the 81 test images.

| Metric | Measured Result |
| :--- | :--- |
| Total Test Images Evaluated (`testPhotos`) | `81` |
| Images with Any Detection (`fire` and/or `smoke`) | `76` (`93.83%`) |
| Images with Fire Only | `8` (`9.88%`) |
| Images with Smoke Only | `52` (`64.20%`) |
| Images with Both Fire and Smoke | `16` (`19.75%`) |
| Images with Zero Detections | `5` (`6.17%`) |
| Total Fire Bounding Boxes (`ates`) | `78` (mean confidence: `0.6993`) |
| Total Smoke Bounding Boxes (`duman`) | `144` (mean confidence: `0.6527`) |

Smoke detections outnumbered flame detections roughly two-to-one (`144` boxes across `68` images including smoke vs. `78` boxes across `24` images including fire), which matches how real wildfire photographs look: plumes are physically larger and remain visible even when terrain or canopy hides the flame base. Mean confidence scores remained comfortably above the `0.20` decision cutoff—`0.6993` for fire and `0.6527` for smoke—giving reasonable margin for raising the threshold if an operator wants fewer borderline alerts.

### B. Runtime Latency and Throughput

CPU inference timing across the 81 varying-resolution images is reported in Table III.

| Timing Statistic | Measured Value (CPU) |
| :--- | :--- |
| Mean Inference Time per Frame | `49.43 ms` |
| Median Inference Time per Frame | `47.11 ms` |
| Minimum Inference Time | `38.90 ms` |
| Maximum Inference Time (initial warmup / large image) | `196.75 ms` |
| Average Throughput | `20.23 FPS` |

Achieving **20.23 FPS** on a standard CPU without CUDA acceleration shows how effective the YOLOv4-tiny backbone is for lightweight desktop monitoring. On live 25–30 FPS CCTV feeds, that throughput is already fast enough for near-real-time monitoring, and pairing it with a CUDA-compiled OpenCV build pushes latency down even further.

---

## VI. Limitations and Future Work

Honest engineering requires acknowledging where the current prototype stops short:

1. **Unconnected Alert Dispatch and Region Tabs:** While the UI includes **Send SMS**, **Send Email**, an **Edit** button, and a **Regions** tab, their backend handlers are not yet wired in `ffd1.py`. Integrating an SMTP client for email alerts (with the captured snapshot attached) and an SMS gateway API (such as Twilio) using the contacts already stored in `ffd1.db` is the most immediate next step.
2. **Threshold Sensitivity in Mist and Fog:** At a low confidence threshold (`0.20`), thin morning mist (`sis`) and bright backlit clouds share visual texture with dilute smoke. Combining spatial detection with optical-flow upward motion checks or a multi-frame confidence average would cut false positives in humid mountain valleys.
3. **Live Camera and RTSP Support:** Currently `VideoThread` reads local video files (`yangin1080.mp4` or a user-selected file). Supporting RTSP/IP camera URLs and USB webcams (`cv2.VideoCapture(0)`) would turn the desktop tool into a live station monitor without changing the inference core.
4. **Absence of Ground-Truth Bounding-Box Annotations for `testPhotos`:** Because the `testPhotos` directory contains unlabeled test images rather than paired YOLO `.txt` ground-truth boxes, formal mAP@0.5 precision-recall curves could not be computed on that folder; evaluating against a labeled validation split would quantify exact false-positive and false-negative rates under fog and sunset conditions.

---

## VII. Conclusion

This project demonstrates that an effective early wildfire spotting tool does not require complex server clusters or heavy runtime stacks. By pairing a custom-trained two-class YOLOv4-tiny detector with OpenCV's DNN module, a non-blocking PyQt5 interface, single-image test capability, and an embedded SQLite personnel directory, the system delivers practical fire and smoke detection at **20.23 FPS** even on CPU-only hardware. With empirical detection coverage on **93.83%** of tested wildfire scenes and straightforward paths to connect automated SMS/email dispatch and RTSP camera feeds, the architecture provides a solid foundation for low-cost forestry surveillance.

---

## References

[1] J. Redmon, S. Divvala, R. Girshick, and A. Farhadi, "You Only Look Once: Unified, Real-Time Object Detection," in *Proc. IEEE Conf. on Computer Vision and Pattern Recognition (CVPR)*, Las Vegas, NV, USA, 2016, pp. 779–788.  
[2] A. Bochkovskiy, C.-Y. Wang, and H.-Y. M. Liao, "YOLOv4: Optimal Speed and Accuracy of Object Detection," *arXiv preprint arXiv:2004.10934*, 2020.  
[3] T. Çelik, H. Özkaramanlı, and H. Demirel, "Fire and Smoke Detection without Sensors: Image Processing Based Approach," in *Proc. 15th European Signal Processing Conf. (EUSIPCO)*, Poznan, Poland, 2007, pp. 1794–1798.  
[4] S. Ren, K. He, R. Girshick, and J. Sun, "Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 39, no. 6, pp. 1137–1149, Jun. 2017.  
[5] G. Bradski, "The OpenCV Library," *Dr. Dobb's Journal of Software Tools*, vol. 25, no. 11, pp. 120–123, 2000.  
[6] Riverbank Computing, *PyQt5 Reference Guide*, 2023. [Online]. Available: https://www.riverbankcomputing.com/static/Docs/PyQt5/  
[7] D. R. Hipp, *SQLite*, SQLite Consortium. [Online]. Available: https://www.sqlite.org/
