from PyQt5 import QtGui, QtWidgets, uic
from PyQt5.QtGui import QPixmap
import os
import sys
import cv2
import time
from PyQt5.QtCore import pyqtSignal, pyqtSlot, Qt, QThread, QProcess
from PyQt5.QtWidgets import QApplication, QFileDialog, QHeaderView, QTableWidgetItem
import numpy as np
import sqlite3


def dict_factory(cursor, row):
    d = {}
    for idx, col in enumerate(cursor.description):
        d[col[0]] = row[idx]
    return d


stop_threads = False


class VideoThread(QThread):
    CONFIDENCE_THRESHOLD = 0.2
    NMS_THRESHOLD = 0.4
    COLORS = [(0, 255, 255), (255, 255, 0), (0, 255, 0), (255, 0, 0)]
    frame_counter = 0
    video_path = "yangin1080.mp4"
    with open("backup/coco.names", "r") as f:
        class_names = [cname.strip() for cname in f.readlines()]

    net = cv2.dnn.readNet("backup/yolov4.ertugrul", "backup/Ertugrul.cfg")
    if hasattr(cv2, "cuda") and cv2.cuda.getCudaEnabledDeviceCount() > 0:
        try:
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
            net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
            print("Using GPU")
        except Exception:
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            print("Using CPU")
    else:
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        print("Using CPU")

    model = cv2.dnn_DetectionModel(net)
    model.setInputParams(size=(416, 416), scale=1 / 255, swapRB=True)

    change_pixmap_signal = pyqtSignal(np.ndarray)
    fire_screenshot_signal = pyqtSignal(np.ndarray)
    smoke_screenshot_signal = pyqtSignal(np.ndarray)
    console_signal = pyqtSignal(str)
    object_name_signal = pyqtSignal(str, int)

    def run(self):
        global stop_threads
        source = int(self.video_path) if str(self.video_path).isdigit() else self.video_path
        vc = cv2.VideoCapture(source)
        if not vc.isOpened():
            self.console_signal.emit(f"Video source '{self.video_path}' not found or unreachable.")
            vc.release()
            return

        while cv2.waitKey(1) < 1:
            grabbed, frame = vc.read()
            if not grabbed:
                break
            frame = self.process_frame(frame)
            self.change_pixmap_signal.emit(frame)
            if stop_threads:
                break
        vc.release()

    def process_frame(self, frame, immediate_alert=False):
        start = time.time()
        classes, scores, boxes = self.model.detect(frame, self.CONFIDENCE_THRESHOLD, self.NMS_THRESHOLD)
        end = time.time()

        fire_detected = False
        smoke_detected = False
        start_drawing = time.time()
        for classid, score, box in zip(classes, scores, boxes):
            class_index = int(np.asarray(classid).item())
            color = self.COLORS[class_index % len(self.COLORS)]
            class_name = self.class_names[class_index]
            display_name = {"ates": "fire", "duman": "smoke"}.get(class_name, class_name)
            label = "%s : %.2f" % (display_name, float(score))
            if class_name == "ates":
                fire_detected = True
                cv2.rectangle(frame, box, (0, 0, 255), 3)
                cv2.putText(frame, label, (box[0], box[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

                if immediate_alert:
                    continue
                if self.frame_counter < 200:
                    self.frame_counter = self.frame_counter + 1
                elif self.frame_counter >= 200:
                    cv2.imwrite("ates%d.jpg" % self.frame_counter, frame)
                    self.fire_screenshot_signal.emit(frame)
                    self.console_signal.emit("Warning: Fire detected.")
                    self.frame_counter = 0

            if class_name == "duman":
                smoke_detected = True
                cv2.rectangle(frame, box, color, 2)
                cv2.putText(frame, label, (box[0], box[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

                if immediate_alert:
                    continue
                if self.frame_counter < 200:
                    self.frame_counter = self.frame_counter + 1
                elif self.frame_counter >= 200:
                    cv2.imwrite("duman%d.jpg" % self.frame_counter, frame)
                    self.smoke_screenshot_signal.emit(frame)
                    self.console_signal.emit("Warning: Smoke detected.")
                    self.frame_counter = 0
        end_drawing = time.time()

        fps_label = "FPS: %.2f (detection time %.2fms)" % (
            1 / max(end - start, 1e-9),
            (end_drawing - start_drawing) * 1000,
        )
        cv2.putText(frame, fps_label, (0, 25), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

        if immediate_alert:
            if fire_detected:
                self.fire_screenshot_signal.emit(frame)
                self.console_signal.emit("Warning: Fire detected.")
            if smoke_detected:
                self.smoke_screenshot_signal.emit(frame)
                self.console_signal.emit("Warning: Smoke detected.")
            if not fire_detected and not smoke_detected:
                self.console_signal.emit("No fire or smoke detected in image.")

        return frame


class Ui(QtWidgets.QMainWindow):
    def __init__(self):
        super(Ui, self).__init__()
        uic.loadUi("FFD1.ui", self)
        self.p = None

        self.display_width = 800
        self.display_height = 600
        self.last_main_frame = None
        self.last_fire_frame = None
        self.last_smoke_frame = None

        self.thread = VideoThread()
        self.thread.change_pixmap_signal.connect(self.update_image)
        self.thread.fire_screenshot_signal.connect(self.fire_screenshot)
        self.thread.smoke_screenshot_signal.connect(self.smoke_screenshot)
        self.thread.console_signal.connect(self.write_to_console)

        self.algilama_butonu.clicked.connect(self.start_detection)
        self.upload_image_button.clicked.connect(self.upload_and_detect_image)
        self.stop_button.clicked.connect(self.stop_detection)
        self.sms_butonu.clicked.connect(self.send_sms_alert)
        self.mail_butonu.clicked.connect(self.send_email_alert)

        self.yetkili_kaydet_butonu.clicked.connect(self.save_authority)
        self.yetkili_duzenle_butonu.clicked.connect(self.focus_edit_authority)
        self.yetkili_sil_butonu.clicked.connect(self.delete_authority)

        self.region_browse_button.clicked.connect(self.browse_region_feed)
        self.region_save_button.clicked.connect(self.save_region)
        self.region_delete_button.clicked.connect(self.delete_region)
        self.region_detect_button.clicked.connect(self.detect_selected_region)

        self.init_regions_table()
        self.configure_tables()
        self.read_authorities()
        self.read_regions()
        self.yetkili_table_widget.itemChanged.connect(self.edit_authority)
        self.regions_table_widget.itemChanged.connect(self.edit_region)

    def init_regions_table(self):
        conn = sqlite3.connect("ffd1.db")
        cur = conn.cursor()
        cur.execute(
            "CREATE TABLE IF NOT EXISTS regions ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "sector_id TEXT, "
            "zone_name TEXT, "
            "feed_source TEXT, "
            "thresholds TEXT, "
            "status TEXT)"
        )
        count = cur.execute("SELECT COUNT(*) FROM regions").fetchone()[0]
        if count == 0:
            cur.executemany(
                "INSERT INTO regions (sector_id, zone_name, feed_source, thresholds, status) VALUES (?,?,?,?,?)",
                [
                    ("SEC-01", "JNU Aravalli Ridge", "ates200.jpg", "0.20 / 0.40", "Active"),
                    ("SEC-02", "Sanjay Van Canopy", "duman200.jpg", "0.20 / 0.40", "Active"),
                    ("SEC-03", "South Perimeter Corridor", "testPhotos", "0.20 / 0.40", "Standby"),
                ],
            )
        conn.commit()
        conn.close()

    def configure_tables(self):
        auth_header = self.yetkili_table_widget.horizontalHeader()
        auth_header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        for col in range(1, 4):
            auth_header.setSectionResizeMode(col, QHeaderView.Stretch)
        self.yetkili_table_widget.verticalHeader().setVisible(False)

        reg_header = self.regions_table_widget.horizontalHeader()
        reg_header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        for col in range(1, 6):
            reg_header.setSectionResizeMode(col, QHeaderView.Stretch)
        self.regions_table_widget.verticalHeader().setVisible(False)

    def start_video_source(self, video_path):
        global stop_threads
        if self.thread.isRunning():
            stop_threads = True
            self.thread.wait()
        stop_threads = False
        self.thread.video_path = video_path
        self.write_to_console(f"Started video detection: {video_path}")
        self.thread.start()

    def start_detection(self):
        video_path = "yangin1080.mp4"
        if not os.path.exists(video_path):
            selected_path, _ = QFileDialog.getOpenFileName(
                self,
                "Select Video File",
                "",
                "Video Files (*.mp4 *.avi *.mov *.mkv);;All Files (*)",
            )
            if not selected_path:
                self.write_to_console("No video file selected.")
                return
            video_path = selected_path
        self.start_video_source(video_path)

    def stop_detection(self):
        global stop_threads
        if self.thread.isRunning():
            stop_threads = True
            self.thread.wait()
            self.write_to_console("Video detection stopped.")
        else:
            self.write_to_console("No active video stream to stop.")

    def run_single_image(self, file_path):
        image_bytes = np.fromfile(file_path, dtype=np.uint8)
        frame = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
        if frame is None:
            self.write_to_console(f"Could not read image: {file_path}")
            return

        self.resim_label2.clear()
        self.resim_label2.setText("Awaiting fire detection...")
        self.resim_label3.clear()
        self.resim_label3.setText("Awaiting smoke detection...")

        self.write_to_console(f"Testing image: {os.path.basename(file_path)}")
        processed = self.thread.process_frame(frame, immediate_alert=True)
        self.update_image(processed)

    def upload_and_detect_image(self, initial_dir=None):
        start_dir = initial_dir if isinstance(initial_dir, str) and os.path.isdir(initial_dir) else (
            "testPhotos" if os.path.isdir("testPhotos") else ""
        )
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Image for Fire/Smoke Detection",
            start_dir,
            "Image Files (*.png *.jpg *.jpeg *.bmp *.webp);;All Files (*)",
        )
        if not file_path:
            return
        self.run_single_image(file_path)

    def send_sms_alert(self):
        count = self.yetkili_table_widget.rowCount()
        self.write_to_console(f"SMS alert queued for {count} registered contact(s) (gateway integration pending).")

    def send_email_alert(self):
        count = self.yetkili_table_widget.rowCount()
        self.write_to_console(f"Email alert queued for {count} registered contact(s) (SMTP integration pending).")

    def focus_edit_authority(self):
        row = self.yetkili_table_widget.currentRow()
        if row < 0:
            self.konsol_ayarlar.appendPlainText("Select a row and double-click any cell to edit.")
            return
        item = self.yetkili_table_widget.item(row, 1)
        if item is not None:
            self.yetkili_table_widget.editItem(item)

    def delete_authority(self):
        row = self.yetkili_table_widget.currentRow()
        if row < 0:
            self.konsol_ayarlar.appendPlainText("Select a contact row to delete.")
            return
        item_id = self.yetkili_table_widget.item(row, 0).text()
        name = self.yetkili_table_widget.item(row, 1).text()
        conn = sqlite3.connect("ffd1.db")
        conn.execute("DELETE FROM yetkili_listesi WHERE id = ?", (item_id,))
        conn.commit()
        conn.close()
        self.read_authorities()
        self.konsol_ayarlar.appendPlainText(f"Deleted contact ID {item_id} ({name}).")

    def browse_region_feed(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Video or Image Source for Sector",
            "",
            "Media Files (*.mp4 *.avi *.mov *.mkv *.jpg *.jpeg *.png *.bmp *.webp);;All Files (*)",
        )
        if file_path:
            self.region_feed_text.setText(file_path)

    def save_region(self):
        sector_id = str(self.region_id_text.text()).strip()
        zone_name = str(self.region_name_text.text()).strip()
        feed_source = str(self.region_feed_text.text()).strip()
        status = str(self.region_status_combo.currentText())
        if not sector_id or not zone_name:
            self.region_log_console.appendPlainText("Enter both Sector ID and Zone Name.")
            return
        if not feed_source:
            feed_source = "testPhotos"

        conn = sqlite3.connect("ffd1.db")
        conn.execute(
            "INSERT INTO regions (sector_id, zone_name, feed_source, thresholds, status) VALUES (?,?,?,?,?)",
            (sector_id, zone_name, feed_source, "0.20 / 0.40", status),
        )
        conn.commit()
        conn.close()
        self.region_id_text.clear()
        self.region_name_text.clear()
        self.region_feed_text.clear()
        self.read_regions()
        self.region_log_console.appendPlainText(f"Added sector {sector_id}: {zone_name} ({status}).")

    def read_regions(self):
        conn = sqlite3.connect("ffd1.db")
        conn.row_factory = dict_factory
        cur = conn.cursor()
        cur.execute("SELECT id, sector_id, zone_name, feed_source, thresholds, status FROM regions")
        rows = cur.fetchall()
        conn.close()

        self.regions_table_widget.blockSignals(True)
        try:
            self.regions_table_widget.setRowCount(len(rows))
            for table_row, row in enumerate(rows):
                id_item = QTableWidgetItem(str(row["id"]))
                id_item.setFlags(id_item.flags() & ~Qt.ItemIsEditable)
                self.regions_table_widget.setItem(table_row, 0, id_item)
                self.regions_table_widget.setItem(table_row, 1, QTableWidgetItem(str(row["sector_id"])))
                self.regions_table_widget.setItem(table_row, 2, QTableWidgetItem(str(row["zone_name"])))
                self.regions_table_widget.setItem(table_row, 3, QTableWidgetItem(str(row["feed_source"])))
                self.regions_table_widget.setItem(table_row, 4, QTableWidgetItem(str(row["thresholds"])))
                self.regions_table_widget.setItem(table_row, 5, QTableWidgetItem(str(row["status"])))
        finally:
            self.regions_table_widget.blockSignals(False)

    def edit_region(self, item):
        columns = ["id", "sector_id", "zone_name", "feed_source", "thresholds", "status"]
        col_index = item.column()
        row_index = item.row()
        db_column = columns[col_index]
        row_id = self.regions_table_widget.item(row_index, 0).text()
        conn = sqlite3.connect("ffd1.db")
        conn.execute(f"UPDATE regions SET {db_column} = ? WHERE id = ?", (item.text(), row_id))
        conn.commit()
        conn.close()
        self.region_log_console.appendPlainText(f"Updated region ID {row_id} ({db_column}).")

    def delete_region(self):
        row = self.regions_table_widget.currentRow()
        if row < 0:
            self.region_log_console.appendPlainText("Select a sector row to delete.")
            return
        row_id = self.regions_table_widget.item(row, 0).text()
        sector_id = self.regions_table_widget.item(row, 1).text()
        conn = sqlite3.connect("ffd1.db")
        conn.execute("DELETE FROM regions WHERE id = ?", (row_id,))
        conn.commit()
        conn.close()
        self.read_regions()
        self.region_log_console.appendPlainText(f"Deleted sector {sector_id} (ID {row_id}).")

    def detect_selected_region(self):
        row = self.regions_table_widget.currentRow()
        if row < 0:
            self.region_log_console.appendPlainText("Select a sector row to run detection.")
            return
        sector_id = self.regions_table_widget.item(row, 1).text()
        zone_name = self.regions_table_widget.item(row, 2).text()
        feed_source = self.regions_table_widget.item(row, 3).text().strip()
        self.sekmeler.setCurrentIndex(0)
        self.write_to_console(f"Activated sector {sector_id} ({zone_name}).")

        image_exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
        if feed_source.lower().endswith(image_exts) and os.path.exists(feed_source):
            self.run_single_image(feed_source)
        elif os.path.isdir(feed_source):
            self.upload_and_detect_image(initial_dir=feed_source)
        elif feed_source.isdigit() or feed_source.startswith(("rtsp://", "http://", "https://")) or os.path.exists(feed_source):
            self.start_video_source(feed_source)
        else:
            self.write_to_console(f"Feed '{feed_source}' not found; select an image or video.")
            self.upload_and_detect_image()

    def fire_screenshot(self, cv_img):
        self.last_fire_frame = cv_img
        qt_img = self.convert_cv_qt(cv_img, self.resim_label2)
        self.resim_label2.setPixmap(qt_img)

    def smoke_screenshot(self, cv_img):
        self.last_smoke_frame = cv_img
        qt_img = self.convert_cv_qt(cv_img, self.resim_label3)
        self.resim_label3.setPixmap(qt_img)

    def write_to_console(self, console_text):
        t = time.localtime()
        current_time = time.strftime("%H:%M:%S", t)
        self.konsol.appendPlainText("[" + current_time + "] " + console_text)

    def save_authority(self):
        full_name = str(self.yetkili_adi_text.text()).strip()
        phone_number = str(self.yetkili_cep_telefonu_text.text()).strip()
        email_address = str(self.yetkili_mail_adresi_text.text()).strip()
        if not full_name and not phone_number and not email_address:
            self.konsol_ayarlar.appendPlainText("Enter at least one contact field before saving.")
            return

        conn = sqlite3.connect("ffd1.db")
        self.konsol_ayarlar.appendPlainText(f"Added: {full_name} | {phone_number} | {email_address}")
        conn.execute(
            "INSERT INTO yetkili_listesi (ad_soyad, ceptel_no, mail_adres) VALUES(?,?,?);",
            (full_name, phone_number, email_address),
        )
        conn.commit()
        conn.close()
        self.yetkili_adi_text.clear()
        self.yetkili_cep_telefonu_text.clear()
        self.yetkili_mail_adresi_text.clear()
        self.read_authorities()
        self.konsol_ayarlar.appendPlainText("Database updated successfully.")

    def read_authorities(self):
        conn = sqlite3.connect("ffd1.db")
        conn.row_factory = dict_factory
        cur = conn.cursor()
        cur.execute("SELECT id, ad_soyad, ceptel_no, mail_adres from yetkili_listesi")
        rows = cur.fetchall()
        conn.close()

        self.yetkili_table_widget.blockSignals(True)
        try:
            self.yetkili_table_widget.setRowCount(len(rows))
            for table_row, row in enumerate(rows):
                id_item = QtWidgets.QTableWidgetItem(str(row["id"]))
                id_item.setFlags(id_item.flags() & ~Qt.ItemIsEditable)
                self.yetkili_table_widget.setItem(table_row, 0, id_item)
                self.yetkili_table_widget.setItem(table_row, 1, QTableWidgetItem(str(row["ad_soyad"])))
                self.yetkili_table_widget.setItem(table_row, 2, QTableWidgetItem(str(row["ceptel_no"])))
                self.yetkili_table_widget.setItem(table_row, 3, QTableWidgetItem(str(row["mail_adres"])))
        finally:
            self.yetkili_table_widget.blockSignals(False)

    def edit_authority(self, item):
        print("Authority read successful:")
        conn = sqlite3.connect("ffd1.db")
        cur = conn.cursor()
        authority_columns = ["id", "ad_soyad", "ceptel_no", "mail_adres"]
        column_index = item.column()
        row_index = item.row()
        db_column = authority_columns[column_index]
        item_id = self.yetkili_table_widget.item(row_index, 0).text()
        print(item_id + " new item: " + item.text())
        cur.execute(f"UPDATE yetkili_listesi set {db_column} = ? where id = ?", (item.text(), item_id))
        conn.commit()
        conn.close()
        self.konsol_ayarlar.appendPlainText(f"Updated ID {item_id} ({db_column}).")

    @pyqtSlot(np.ndarray)
    def update_image(self, frame):
        self.last_main_frame = frame
        qt_img = self.convert_cv_qt(frame, self.resim_label)
        self.resim_label.setPixmap(qt_img)

    def convert_cv_qt(self, cv_img, target_label=None):
        rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        convert_to_qt_format = QtGui.QImage(rgb_image.data, w, h, bytes_per_line, QtGui.QImage.Format_RGB888)
        target_w = target_label.width() - 8 if target_label and target_label.width() > 20 else self.display_width
        target_h = target_label.height() - 8 if target_label and target_label.height() > 20 else self.display_height
        p = convert_to_qt_format.scaled(target_w, target_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        return QPixmap.fromImage(p)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.last_main_frame is not None:
            self.resim_label.setPixmap(self.convert_cv_qt(self.last_main_frame, self.resim_label))
        if self.last_fire_frame is not None:
            self.resim_label2.setPixmap(self.convert_cv_qt(self.last_fire_frame, self.resim_label2))
        if self.last_smoke_frame is not None:
            self.resim_label3.setPixmap(self.convert_cv_qt(self.last_smoke_frame, self.resim_label3))

    def start_process(self):
        if self.p is None:
            print("Process is running")
            self.p = QProcess()
            self.p.finished.connect(self.process_finished)
            self.p.start("python detectImgsTiny.py")

    def process_finished(self):
        print("Process execution completed.")
        self.p = None


if __name__ == "__main__":
    app = QApplication(sys.argv)
    a = Ui()
    a.show()
    sys.exit(app.exec_())
