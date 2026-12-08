import cv2
import time
import threading
import socket
import subprocess
import ctypes
import numpy as np
from ultralytics import YOLO

URL = "tcp://rc-car-pi.local:5000"
WINDOW_NAME = "YOLO + CSRT Target Tracking"

UDP_HOST = "rc-car-pi.local"
UDP_PORT = 6000

UDP_IP = socket.gethostbyname(UDP_HOST)
UDP_TARGET = (UDP_IP, UDP_PORT)

print("UDP hedef IP:", UDP_IP)

udp_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

SERVO_SEND_INTERVAL = 0.10  # 10 Hz
last_servo_send = 0.0

# =========================================================
# MANUEL MOTOR KONTROLU
# =========================================================

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CONTROL_PANEL_HEIGHT = 180

MOTOR_REFRESH_INTERVAL = 0.10  # Hareket komutunu 10 Hz tazele
last_motor_send = 0.0
current_motor_command = "MS"
mouse_motor_command = None

MOTOR_LABELS = {
    "MF": "FORWARD",
    "MB": "BACKWARD",
    "ML": "LEFT",
    "MR": "RIGHT",
    "MS": "STOP"
}

# Windows'ta W/A/S/D tuslarinin basili tutulma durumunu okumak icin.
# Ek paket gerektirmez.
user32 = ctypes.windll.user32 if hasattr(ctypes, "windll") else None


# =========================================================
# SERVO KALIBRASYONU
# =========================================================

PAN_CENTER = 1325
PAN_MIN = 900
PAN_MAX = 1625

TILT_CENTER = 900
TILT_MIN = 625
TILT_MAX = 1175

PAN_STEP_GAIN = 20.0
TILT_STEP_GAIN = 17.0

DEADBAND = 0.08

current_pan = float(PAN_CENTER)
current_tilt = float(TILT_CENTER)

# =========================================================
# TRACKING AYARLARI
# =========================================================

# CSRT bir-iki kare hata yaparsa hemen hedefi kaybetme.
MAX_CSRT_FAILURES = 5

# CSRT'nin baska bir seye kaymasini kontrol etmek icin
# ara sira YOLO ile dogrulama yap.
VALIDATE_EVERY_N_FRAMES = 1000000

# Arka arkaya bu kadar YOLO dogrulamasi basarisiz olursa
# hedef gercekten kayip kabul edilir.
MAX_VALIDATION_FAILURES = 6

# CSRT kutusu ile YOLO kutusu arasinda beklenen minimum overlap.
MIN_VALIDATION_IOU = 0.05


# =========================================================
# GLOBAL DURUM
# =========================================================

current_detections = []

selection_frame = None

pending_selection = None
pending_frame = None

tracker = None

tracking_active = False
target_lost = False

selected_class_id = None

csrt_failure_count = 0
validation_failure_count = 0
tracking_frame_count = 0


# =========================================================
# EN GUNCEL KAREYI OKUYAN THREAD
# =========================================================

# =========================================================
# EN GUNCEL KAREYI FFMPEG ILE OKUYAN THREAD
# =========================================================

class LatestFrame:

    def __init__(self, url):

        self.width = CAMERA_WIDTH
        self.height = CAMERA_HEIGHT
        self.frame_size = self.width * self.height * 3

        self.process = subprocess.Popen(
            [
                "ffmpeg",
                "-loglevel", "error",
                "-fflags", "nobuffer",
                "-flags", "low_delay",
                "-f", "mjpeg",
                "-i", url,
                "-pix_fmt", "bgr24",
                "-f", "rawvideo",
                "pipe:1"
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL
        )

        self.frame = None
        self.frame_id = 0

        self.lock = threading.Lock()
        self.running = True

        self.thread = threading.Thread(
            target=self._reader,
            daemon=True
        )

        self.thread.start()

    def _read_exact_frame(self):

        buffer = bytearray(self.frame_size)
        view = memoryview(buffer)

        received = 0

        while self.running and received < self.frame_size:

            count = self.process.stdout.readinto(
                view[received:]
            )

            if count is None:
                continue

            if count == 0:
                return None

            received += count

        if received != self.frame_size:
            return None

        return buffer

    def _reader(self):

        while self.running:

            raw = self._read_exact_frame()

            if raw is None:
                print("FFmpeg raw frame akisi kesildi.")
                break

            frame = np.frombuffer(
                raw,
                dtype=np.uint8
            ).reshape(
                self.height,
                self.width,
                3
            )

            with self.lock:

                self.frame = frame.copy()
                self.frame_id += 1

                if self.frame_id % 30 == 0:
                    print(
                        "RAW FRAME OK:",
                        self.frame_id
                    )

    def get(self):

        with self.lock:

            if self.frame is None:
                return None, -1

            return (
                self.frame.copy(),
                self.frame_id
            )

    def stop(self):

        self.running = False

        if self.process.poll() is None:
            self.process.terminate()

        try:
            self.process.wait(timeout=2)

        except subprocess.TimeoutExpired:
            self.process.kill()
# =========================================================
# MANUEL MOTOR YARDIMCI FONKSIYONLARI
# =========================================================

def send_motor_command(command, force=False):

    global current_motor_command
    global last_motor_send

    now = time.perf_counter()
    state_changed = command != current_motor_command

    if (
        not force
        and not state_changed
        and now - last_motor_send < MOTOR_REFRESH_INTERVAL
    ):
        return

    udp_socket.sendto(
        command.encode(),
        UDP_TARGET
    )

    current_motor_command = command
    last_motor_send = now

    # Heartbeat paketlerini konsola basma; sadece durum degisimini goster.
    if state_changed or force:
        print(
            "MOTOR UDP:",
            command,
            "-",
            MOTOR_LABELS.get(command, command)
        )


def get_control_buttons():

    panel_top = CAMERA_HEIGHT

    return {
        "MF": (270, panel_top + 10, 370, panel_top + 50),
        "ML": (135, panel_top + 60, 235, panel_top + 100),
        "MS": (270, panel_top + 60, 370, panel_top + 100),
        "MR": (405, panel_top + 60, 505, panel_top + 100),
        "MB": (270, panel_top + 110, 370, panel_top + 150),
    }


def point_in_rect(x, y, rect):

    x1, y1, x2, y2 = rect

    return (
        x1 <= x <= x2
        and
        y1 <= y <= y2
    )


def is_tracking_window_active():

    # Klavye kontrolu sadece bu OpenCV penceresi on plandayken aktif olsun.
    # Boylece baska bir programa W/A/S/D yazarken arac hareket etmez.
    if user32 is None:
        return True

    hwnd = user32.FindWindowW(
        None,
        WINDOW_NAME
    )

    if not hwnd:
        return False

    return user32.GetForegroundWindow() == hwnd


def key_is_down(vk_code):

    if user32 is None:
        return False

    return bool(
        user32.GetAsyncKeyState(vk_code)
        &
        0x8000
    )


def get_keyboard_motor_command():

    if not is_tracking_window_active():
        return "MS"

    # SPACE her zaman STOP'a onceliklidir.
    if key_is_down(0x20):
        return "MS"

    pressed = []

    if key_is_down(ord("W")):
        pressed.append("MF")

    if key_is_down(ord("S")):
        pressed.append("MB")

    if key_is_down(ord("A")):
        pressed.append("ML")

    if key_is_down(ord("D")):
        pressed.append("MR")

    # Simdilik capraz/ayni anda iki yon kabul etmiyoruz.
    # Birden fazla tus basiliysa guvenli sekilde dur.
    if len(pressed) != 1:
        return "MS"

    return pressed[0]


def update_motor_control():

    global mouse_motor_command

    # SPACE her durumda acil STOP'tur; mouse butonu basili olsa bile.
    if user32 is not None and key_is_down(0x20):

        mouse_motor_command = None
        send_motor_command(
            "MS",
            force=True
        )
        return

    # Mouse butonu pencere disinda birakilirsa veya pencere odagi kaybolursa
    # takili kalmis hareket komutunu guvenli sekilde iptal et.
    if mouse_motor_command is not None and user32 is not None:

        if (
            not key_is_down(0x01)
            or
            not is_tracking_window_active()
        ):

            mouse_motor_command = None

    # Mouse ile bir yon butonuna basili tutuluyorsa mouse komutu oncelikli.
    if mouse_motor_command is not None:
        desired_command = mouse_motor_command
    else:
        desired_command = get_keyboard_motor_command()

    send_motor_command(
        desired_command
    )


def draw_control_panel(frame):

    panel = np.zeros(
        (
            CONTROL_PANEL_HEIGHT,
            CAMERA_WIDTH,
            3
        ),
        dtype=np.uint8
    )

    display = np.vstack(
        (
            frame,
            panel
        )
    )

    buttons = get_control_buttons()

    for command, rect in buttons.items():

        x1, y1, x2, y2 = rect

        active = (
            command == current_motor_command
            and
            command != "MS"
        )

        # Aktif komutu daha parlak goster.
        fill = (85, 85, 85) if active else (45, 45, 45)

        if command == "MS":
            fill = (70, 70, 70)

        cv2.rectangle(
            display,
            (x1, y1),
            (x2, y2),
            fill,
            -1
        )

        cv2.rectangle(
            display,
            (x1, y1),
            (x2, y2),
            (200, 200, 200),
            1
        )

        button_text = {
            "MF": "FORWARD  W",
            "MB": "BACK  S",
            "ML": "LEFT  A",
            "MR": "RIGHT  D",
            "MS": "STOP SPACE"
        }[command]

        text_size = cv2.getTextSize(
            button_text,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            1
        )[0]

        text_x = x1 + (x2 - x1 - text_size[0]) // 2
        text_y = y1 + (y2 - y1 + text_size[1]) // 2

        cv2.putText(
            display,
            button_text,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

    status = MOTOR_LABELS.get(
        current_motor_command,
        current_motor_command
    )

    cv2.putText(
        display,
        f"MANUAL DRIVE: {status}",
        (15, CAMERA_HEIGHT + 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    cv2.putText(
        display,
        "Hold W/A/S/D or hold a button. Release = STOP.",
        (15, CAMERA_HEIGHT + CONTROL_PANEL_HEIGHT - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (180, 180, 180),
        1,
        cv2.LINE_AA
    )

    return display


# =========================================================
# IOU HESABI
# =========================================================

def calculate_iou(box_a, box_b):

    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)

    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)

    intersection = inter_w * inter_h

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

    union = area_a + area_b - intersection

    if union <= 0:
        return 0.0

    return intersection / union


# =========================================================
# HEDEFI KAYIP DURUMUNA AL
# =========================================================

def set_target_lost():

    global tracker
    global tracking_active
    global target_lost
    global current_detections
    global selection_frame
    global pending_selection
    global pending_frame

    tracker = None

    tracking_active = False
    target_lost = True

    current_detections = []
    selection_frame = None

    pending_selection = None
    pending_frame = None

    print("TARGET LOST")
    print("R tusuna basarak yeni hedef secebilirsin.")


# =========================================================
# MOUSE ILE YOLO NESNESI SEC
# =========================================================

def mouse_callback(event, x, y, flags, param):

    global pending_selection
    global pending_frame

    global current_detections
    global selection_frame

    global tracking_active
    global target_lost
    global mouse_motor_command

    # -----------------------------------------------------
    # ALT PANELDEKI MANUEL SURUS BUTONLARI
    # -----------------------------------------------------

    if y >= CAMERA_HEIGHT:

        if event == cv2.EVENT_LBUTTONDOWN:

            for command, rect in get_control_buttons().items():

                if point_in_rect(x, y, rect):

                    mouse_motor_command = command
                    send_motor_command(
                        command,
                        force=True
                    )
                    return

        if event == cv2.EVENT_LBUTTONUP:

            if mouse_motor_command is not None:

                mouse_motor_command = None
                send_motor_command(
                    "MS",
                    force=True
                )

            return

        return

    # Mouse panelden cikmis olsa bile buton birakildiginda dur.
    if event == cv2.EVENT_LBUTTONUP:

        if mouse_motor_command is not None:

            mouse_motor_command = None
            send_motor_command(
                "MS",
                force=True
            )

        return

    if event != cv2.EVENT_LBUTTONDOWN:
        return

    # Takip sirasinda mouse ile hedef degistirme.
    if tracking_active:
        return

    # Hedef kayipsa once R basilmali.
    if target_lost:

        print("Hedef kayip. Once R tusuna bas.")
        return

    if selection_frame is None:
        return

    candidates = []

    for detection in current_detections:

        x1 = detection["x1"]
        y1 = detection["y1"]
        x2 = detection["x2"]
        y2 = detection["y2"]

        if (
            x1 <= x <= x2
            and
            y1 <= y <= y2
        ):

            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2

            distance = (
                (x - cx) ** 2
                +
                (y - cy) ** 2
            )

            candidates.append(
                (
                    distance,
                    detection
                )
            )

    if len(candidates) == 0:

        print(
            "Tiklanan yerde YOLO nesnesi yok."
        )

        return

    # Birden fazla kutu ust usteyse tiklamaya en yakin
    # kutunun merkezini sec.
    candidates.sort(
        key=lambda item: item[0]
    )

    selected = candidates[0][1]

    pending_selection = selected.copy()

    # Tracker'i tam olarak kullanicinin gordugu
    # kare uzerinde baslat.
    pending_frame = selection_frame.copy()

    print(
        "Hedef secildi. CSRT kilidi baslatiliyor..."
    )


# =========================================================
# VIDEO VE YOLO BASLAT
# =========================================================

stream = LatestFrame(URL)

print("Kamera baglandi.")
print("YOLO yukleniyor...")

model = YOLO("yolov8n.pt")

print("YOLO hazir.")
print("")
print("Bir nesnenin kutusuna tikla.")
print("R = hedefi birak / yeniden sec")
print("Q = cikis")
print("")
print("MANUEL ARAC KONTROLU:")
print("W = ileri, S = geri, A = sol, D = sag")
print("SPACE = STOP")
print("Tus basili tutuldugu surece hareket eder; birakinca durur.")

cv2.namedWindow(WINDOW_NAME)

cv2.setMouseCallback(
    WINDOW_NAME,
    mouse_callback
)

# Program baslarken motorlar kesinlikle duruyor olsun.
send_motor_command(
    "MS",
    force=True
)

last_frame_id = -1


try:

    while True:

        frame, frame_id = stream.get()

        if frame is None:
            # Video gecici olarak gelmese bile manuel surus/STOP kontrolu calissin.
            update_motor_control()
            cv2.waitKey(1)
            time.sleep(0.001)
            continue

        if frame_id == last_frame_id:
            # Yeni kare beklerken de tus birakma ve STOP durumunu izle.
            update_motor_control()
            cv2.waitKey(1)
            time.sleep(0.001)
            continue

        last_frame_id = frame_id

        frame_height, frame_width = frame.shape[:2]

        center_x = frame_width // 2
        center_y = frame_height // 2


        # =================================================
        # KAMERA MERKEZI
        # =================================================

        cv2.drawMarker(
            frame,
            (center_x, center_y),
            (0, 255, 255),
            cv2.MARKER_CROSS,
            25,
            2
        )


        # =================================================
        # MOUSE ILE YENI HEDEF SECILDIYSE CSRT BASLAT
        # =================================================

        if (
            pending_selection is not None
            and
            pending_frame is not None
            and
            not tracking_active
            and
            not target_lost
        ):

            x1 = pending_selection["x1"]
            y1 = pending_selection["y1"]
            x2 = pending_selection["x2"]
            y2 = pending_selection["y2"]

            bbox = (
                int(x1),
                int(y1),
                int(x2 - x1),
                int(y2 - y1)
            )

            tracker = cv2.TrackerCSRT_create()

            tracker.init(
                pending_frame,
                bbox
            )

            selected_class_id = pending_selection["class_id"]

            tracking_active = True
            target_lost = False

            csrt_failure_count = 0
            validation_failure_count = 0
            tracking_frame_count = 0

            pending_selection = None
            pending_frame = None

            current_detections = []
            selection_frame = None

            print("TARGET LOCKED - CSRT aktif.")


        # =================================================
        # TARGET LOST DURUMU
        # =================================================

        if target_lost:

            cv2.putText(
                frame,
                "TARGET LOST - PRESS R",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )


        # =================================================
        # HEDEF YOK -> YOLO SECIM MODU
        # =================================================

        elif not tracking_active:

            yolo_start = time.perf_counter()

            result = model(
                frame,
                imgsz=640,
                conf=0.35,
                device=0,
                verbose=False
            )[0]

            yolo_time = (
                time.perf_counter()
                -
                yolo_start
            )

            current_detections = []

            # Mouse tiklamasi icin overlay'siz kareyi sakla.
            selection_frame = frame.copy()

            if (
                result.boxes is not None
                and
                len(result.boxes) > 0
            ):

                boxes = (
                    result.boxes.xyxy
                    .cpu()
                    .numpy()
                )

                classes = (
                    result.boxes.cls
                    .int()
                    .cpu()
                    .tolist()
                )

                confidences = (
                    result.boxes.conf
                    .cpu()
                    .tolist()
                )

                for box, class_id, confidence in zip(
                    boxes,
                    classes,
                    confidences
                ):

                    x1, y1, x2, y2 = map(
                        int,
                        box
                    )

                    detection = {
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                        "class_id": int(class_id),
                        "confidence": float(confidence)
                    }

                    current_detections.append(
                        detection
                    )

                    # Aday nesneler - ince gri kutu.
                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (130, 130, 130),
                        1
                    )

            cv2.putText(
                frame,
                "CLICK OBJECT TO LOCK",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            yolo_fps = (
                1 / yolo_time
                if yolo_time > 0
                else 0
            )

            cv2.putText(
                frame,
                f"YOLO FPS: {yolo_fps:.1f}",
                (20, frame_height - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )


        # =================================================
        # CSRT TAKIP MODU
        # =================================================

        else:

            tracking_frame_count += 1

            track_start = time.perf_counter()

            success, bbox = tracker.update(
                frame
            )

            track_time = (
                time.perf_counter()
                -
                track_start
            )
            if track_time > 0.20:
                print(
                    "CSRT YAVAS:",
                    f"{track_time:.3f}",
                    "saniye"
                )


            # =============================================
            # CSRT BU KAREDE BASARILI
            # =============================================

            if success:

                csrt_failure_count = 0

                x, y, w, h = map(
                    int,
                    bbox
                )

                # Gecersiz kutuyu reddet.
                if w <= 2 or h <= 2:

                    set_target_lost()

                else:

                    x1 = x
                    y1 = y
                    x2 = x + w
                    y2 = y + h

                    target_x = x + w // 2
                    target_y = y + h // 2


                    # =====================================
                    # PERIYODIK YOLO DOGRULAMASI
                    # =====================================

                    if (
                        tracking_frame_count
                        %
                        VALIDATE_EVERY_N_FRAMES
                        ==
                        0
                    ):

                        validation_result = model(
                            frame,
                            imgsz=640,
                            conf=0.25,
                            device=0,
                            verbose=False
                        )[0]

                        validation_ok = False

                        if (
                            validation_result.boxes
                            is not None
                            and
                            len(validation_result.boxes) > 0
                        ):

                            validation_boxes = (
                                validation_result.boxes.xyxy
                                .cpu()
                                .numpy()
                            )

                            validation_classes = (
                                validation_result.boxes.cls
                                .int()
                                .cpu()
                                .tolist()
                            )

                            tracker_box = (
                                x1,
                                y1,
                                x2,
                                y2
                            )

                            best_iou = 0.0

                            for detected_box, detected_class in zip(
                                validation_boxes,
                                validation_classes
                            ):

                                # Sadece ilk sectigimiz nesne sinifini
                                # dogrulama adayi yap.
                                if (
                                    int(detected_class)
                                    !=
                                    selected_class_id
                                ):
                                    continue

                                dx1, dy1, dx2, dy2 = map(
                                    int,
                                    detected_box
                                )

                                iou = calculate_iou(
                                    tracker_box,
                                    (
                                        dx1,
                                        dy1,
                                        dx2,
                                        dy2
                                    )
                                )

                                best_iou = max(
                                    best_iou,
                                    iou
                                )

                            if (
                                best_iou
                                >=
                                MIN_VALIDATION_IOU
                            ):

                                validation_ok = True

                        if validation_ok:

                            validation_failure_count = 0

                        else:

                            validation_failure_count += 1

                            print(
                                "YOLO validation miss:",
                                validation_failure_count,
                                "/",
                                MAX_VALIDATION_FAILURES
                            )


                    # =====================================
                    # GERCEKTEN KAYIP MI?
                    # =====================================

                    # YOLO birkac kez hedefi dogrulayamasa bile
                    # CSRT hala takip ediyorsa hemen hedefi kaybetme.

                    near_edge = (
                            x1 <= 5
                            or y1 <= 5
                            or x2 >= frame_width - 5
                            or y2 >= frame_height - 5
                    )

                    if (
                            validation_failure_count >= MAX_VALIDATION_FAILURES
                            and near_edge
                    ):

                        set_target_lost()

                    else:

                        # =================================
                        # GORUNTU HATASI
                        # =================================

                        error_x = (
                            target_x
                            -
                            center_x
                        )

                        error_y = (
                            target_y
                            -
                            center_y
                        )

                        e_x = (
                            error_x
                            /
                            center_x
                        )

                        e_y = (
                            error_y
                            /
                            center_y
                        )


                        # Deadband
                        if abs(e_x) < DEADBAND:
                            e_x = 0

                        if abs(e_y) < DEADBAND:
                            e_y = 0


                        # =================================
                        # SERVO KOMUT HESABI
                        # =================================

                        # Hedef sagda -> PAN azalir
                        # Hedef sağdaysa PAN azalir, soldaysa artar
                        current_pan -= PAN_STEP_GAIN * e_x

                        # Hedef asagidaysa TILT azalir, yukaridaysa artar
                        current_tilt -= TILT_STEP_GAIN * e_y

                        # Servo sinirlari
                        current_pan = max(PAN_MIN, min(PAN_MAX, current_pan))
                        current_tilt = max(TILT_MIN, min(TILT_MAX, current_tilt))

                        # STM32'ye gonderilecek degerler
                        pan_us = int(round(current_pan))
                        tilt_us = int(round(current_tilt))


                        pan_us = max(
                            PAN_MIN,
                            min(
                                PAN_MAX,
                                pan_us
                            )
                        )

                        tilt_us = max(
                            TILT_MIN,
                            min(
                                TILT_MAX,
                                tilt_us
                            )
                        )
                        # =================================
                        # SERVO KOMUTUNU PI'YE GONDER
                        # =================================

                        now = time.perf_counter()

                        if now - last_servo_send >= SERVO_SEND_INTERVAL:
                            command = f"P{pan_us},T{tilt_us}"

                            print("UDP GONDER:", command)

                            udp_socket.sendto(
                                command.encode(),
                                UDP_TARGET
                            )
                            last_servo_send = now


                        # =================================
                        # GORSEL
                        # =================================

                        cv2.rectangle(
                            frame,
                            (x1, y1),
                            (x2, y2),
                            (0, 255, 0),
                            3
                        )

                        cv2.circle(
                            frame,
                            (
                                target_x,
                                target_y
                            ),
                            6,
                            (0, 0, 255),
                            -1
                        )

                        cv2.line(
                            frame,
                            (
                                center_x,
                                center_y
                            ),
                            (
                                target_x,
                                target_y
                            ),
                            (255, 0, 0),
                            2
                        )

                        cv2.putText(
                            frame,
                            "TARGET LOCKED - CSRT",
                            (20, 35),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 255, 0),
                            2
                        )

                        cv2.putText(
                            frame,
                            f"PAN: {pan_us}",
                            (20, 70),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (255, 255, 255),
                            2
                        )

                        cv2.putText(
                            frame,
                            f"TILT: {tilt_us}",
                            (20, 105),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (255, 255, 255),
                            2
                        )

                        cv2.putText(
                            frame,
                            f"eX: {e_x:.2f}  eY: {e_y:.2f}",
                            (20, 140),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (255, 255, 255),
                            2
                        )

                        track_fps = (
                            1 / track_time
                            if track_time > 0
                            else 0
                        )

                        cv2.putText(
                            frame,
                            f"CSRT FPS: {track_fps:.1f}",
                            (20, frame_height - 20),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (255, 255, 255),
                            2
                        )


            # =============================================
            # CSRT BU KAREDE HEDEFI BULAMADI
            # =============================================

            else:

                csrt_failure_count += 1

                cv2.putText(
                    frame,
                    (
                        f"TRACK WEAK "
                        f"{csrt_failure_count}/"
                        f"{MAX_CSRT_FAILURES}"
                    ),
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 165, 255),
                    2
                )

                if (
                    csrt_failure_count
                    >=
                    MAX_CSRT_FAILURES
                ):

                    set_target_lost()


        # =================================================
        # MANUEL MOTOR KONTROLU + GORUNTUYU GOSTER
        # =================================================

        update_motor_control()

        display_frame = draw_control_panel(
            frame
        )

        cv2.imshow(
            WINDOW_NAME,
            display_frame
        )

        key = (
            cv2.waitKey(1)
            &
            0xFF
        )

        # Pencere X ile kapatilirsa da araci durdurup cik.
        try:
            if cv2.getWindowProperty(
                WINDOW_NAME,
                cv2.WND_PROP_VISIBLE
            ) < 1:

                send_motor_command(
                    "MS",
                    force=True
                )
                break

        except cv2.error:

            send_motor_command(
                "MS",
                force=True
            )
            break


        # =================================================
        # Q = CIKIS
        # =================================================

        if key == ord("q"):

            send_motor_command(
                "MS",
                force=True
            )

            break


        # =================================================
        # R = HEDEFI RESETLE
        # =================================================

        if key == ord("r"):

            tracker = None

            tracking_active = False
            target_lost = False

            selected_class_id = None

            pending_selection = None
            pending_frame = None

            selection_frame = None
            current_detections = []

            csrt_failure_count = 0
            validation_failure_count = 0
            tracking_frame_count = 0

            print("")
            print("TARGET RESET")
            print("YOLO secim modu tekrar aktif.")


finally:

    # Cikis, hata veya pencere kapanmasinda motorlari durdur.
    # UDP kaybi ihtimaline karsi STOP'u birkac kez gonder.
    for _ in range(3):

        try:
            udp_socket.sendto(
                b"MS",
                UDP_TARGET
            )

        except OSError:
            pass

        time.sleep(0.03)

    stream.stop()

    udp_socket.close()

    cv2.destroyAllWindows()