
    
    # modules/camera.py
import cv2
import os
import time
from datetime import datetime
import tkinter as tk
from tkinter import filedialog


def get_save_path(folder="data/raw"):
    os.makedirs(folder, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join(folder, f"capture_{timestamp}.png")


def capture_from_webcam(save_folder="data/raw"):
    cap = None

    for index in range(3):
        test = cv2.VideoCapture(index, cv2.CAP_DSHOW)  # DirectShow: MSMF crash fix
        if not test.isOpened():
            test.release()
            continue

        # Warm-up: flush initial blank/corrupt frames
        for _ in range(5):
            test.read()
            time.sleep(0.05)

        ret, frame = test.read()
        if ret and frame is not None and frame.sum() > 0:
            cap = test
            print(f"Camera found at index {index}")
            break
        test.release()

    if cap is None:
        raise RuntimeError("No working camera found. Check if webcam is connected and not in use.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("Camera ready! [S] Save | [Q] Quit")

    saved_path = None

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        display = frame.copy()
        cv2.putText(display, "Press [S] to Save  |  [Q] to Quit",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (0, 255, 0), 2, cv2.LINE_AA)

        cv2.imshow("Webcam Preview", display)
        key = cv2.waitKey(1) & 0xFF

        if key in (ord("s"), ord("S")):
            save_path = get_save_path(save_folder)
            cv2.imwrite(save_path, frame)
            saved_path = save_path
            break
        elif key in (ord("q"), ord("Q")):
            break

    cap.release()
    cv2.destroyAllWindows()
    return saved_path


def capture_from_file(save_folder="data/raw"):
    root = tk.Tk()
    root.withdraw()
    file_path = filedialog.askopenfilename(
        title="Select Image",
        filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp *.webp")]
    )
    root.destroy()

    if not file_path:
        print("No file selected.")
        return None

    os.makedirs(save_folder, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = os.path.join(save_folder, f"capture_{timestamp}.png")
    img = cv2.imread(file_path)
    cv2.imwrite(save_path, img)
    print(f"File copied: {save_path}")
    return save_path


def capture_image(save_folder="data/raw"):
    print("\n=== Select Image Source ===")
    print("[1] Laptop Webcam")
    print("[2] Select from File")
    choice = input("\nOption (1/2): ").strip()

    if choice == "1":
        return capture_from_webcam(save_folder)
    elif choice == "2":
        return capture_from_file(save_folder)
    else:
        print("Invalid choice! Using laptop webcam.")
        return capture_from_webcam(save_folder)


if __name__ == "__main__":
    path = capture_image()
    print(f"Saved: {path}" if path else "No image captured.")