"""
app.py — desktop GUI for the attendance system (Tkinter).

Three actions:
  1. Register a new person  -> capture face samples + retrain
  2. Take attendance        -> live webcam, recognize faces, mark them present
  3. View attendance log    -> table of who was marked, when

Run from the project root:  python src/app.py
"""

import threading
import tkinter as tk
from tkinter import ttk, simpledialog, messagebox

import cv2

from storage import Storage
from face_engine import FaceEngine, CONFIDENCE_THRESHOLD


class AttendanceApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Face Recognition Attendance")
        self.root.geometry("420x520")
        self.root.configure(bg="#0e1626")

        self.storage = Storage()
        try:
            self.engine = FaceEngine()
        except RuntimeError as e:
            messagebox.showerror("Setup error", str(e))
            root.destroy()
            return

        self._build_ui()

    def _build_ui(self):
        tk.Label(self.root, text="Attendance System", bg="#0e1626", fg="#f4f7fc",
                 font=("Segoe UI", 20, "bold")).pack(pady=(28, 4))
        tk.Label(self.root, text="LBPH face recognition · OpenCV", bg="#0e1626",
                 fg="#8294b4", font=("Segoe UI", 10)).pack(pady=(0, 26))

        self._button("➕  Register New Person", self.register)
        self._button("📷  Take Attendance", self.take_attendance)
        self._button("📋  View Attendance Log", self.view_log)

        self.status = tk.Label(self.root, text="Ready.", bg="#0e1626", fg="#8294b4",
                               font=("Segoe UI", 9), wraplength=360, justify="center")
        self.status.pack(side="bottom", pady=18)

    def _button(self, text, cmd):
        b = tk.Button(self.root, text=text, command=cmd, font=("Segoe UI", 12),
                      bg="#1a2740", fg="#f4f7fc", activebackground="#243352",
                      activeforeground="#fff", relief="flat", bd=0,
                      width=26, height=2, cursor="hand2")
        b.pack(pady=8)

    def set_status(self, msg):
        self.status.config(text=msg)
        self.root.update_idletasks()

    # ---------- 1. REGISTER ----------

    def register(self):
        user_id = simpledialog.askstring("Register", "Enter a numeric ID for this person:")
        if not user_id:
            return
        if not user_id.isdigit():
            messagebox.showwarning("Invalid", "ID must be a number (e.g. 101).")
            return
        name = simpledialog.askstring("Register", "Enter the person's name:")
        if not name:
            return

        self.set_status(f"Opening camera to capture {name}'s face… look at the camera.")
        try:
            captured = self.engine.capture_samples(user_id)
        except RuntimeError as e:
            messagebox.showerror("Camera error", str(e))
            self.set_status("Ready.")
            return

        if captured == 0:
            messagebox.showwarning("No face", "No face was captured. Try again with better lighting.")
            self.set_status("Ready.")
            return

        self.set_status("Training the recognizer…")
        self.storage.add_user(user_id, name)
        n = self.engine.train()
        messagebox.showinfo("Registered",
                            f"Captured {captured} samples for {name}.\n"
                            f"Model retrained on {n} total face images.")
        self.set_status(f"{name} registered.")

    # ---------- 2. TAKE ATTENDANCE ----------

    def take_attendance(self):
        if not self.storage.get_users():
            messagebox.showwarning("No users", "Register at least one person first.")
            return
        self.set_status("Opening camera. Press ESC in the camera window to stop.")
        # Run the camera loop on the main thread (OpenCV windows prefer this).
        self._attendance_loop()

    def _attendance_loop(self):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            messagebox.showerror("Camera error", "Could not open webcam.")
            return
        marked_this_session = set()
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                for (x, y, w, h) in self.engine.detect_faces(gray):
                    user_id, distance = self.engine.recognize(gray[y:y + h, x:x + w])
                    if user_id is not None:
                        name = self.storage.get_user_name(user_id) or f"ID {user_id}"
                        label = f"{name} ({distance:.0f})"
                        color = (0, 200, 0)
                        if user_id not in marked_this_session:
                            newly = self.storage.mark_attendance(user_id, name)
                            marked_this_session.add(user_id)
                            if newly:
                                self.set_status(f"Marked present: {name}")
                    else:
                        label, color = "Unknown", (0, 0, 255)
                    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                    cv2.putText(frame, label, (x, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                cv2.putText(frame, "Press ESC to stop", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.imshow("Attendance - live", frame)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()
        self.set_status("Attendance session ended.")

    # ---------- 3. VIEW LOG ----------

    def view_log(self):
        rows = self.storage.get_attendance()
        win = tk.Toplevel(self.root)
        win.title("Attendance Log")
        win.geometry("560x420")
        win.configure(bg="#0e1626")

        cols = ("Name", "ID", "Date", "Time")
        tree = ttk.Treeview(win, columns=cols, show="headings")
        for c in cols:
            tree.heading(c, text=c)
            tree.column(c, width=130, anchor="center")
        for name, uid, on, at in rows:
            time_part = at.split("T")[1][:8] if "T" in str(at) else str(at)
            tree.insert("", "end", values=(name, uid, on, time_part))
        tree.pack(fill="both", expand=True, padx=12, pady=12)

        if not rows:
            tk.Label(win, text="No attendance recorded yet.",
                     bg="#0e1626", fg="#8294b4").pack(pady=10)


if __name__ == "__main__":
    root = tk.Tk()
    AttendanceApp(root)
    root.mainloop()
