import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk, ImageEnhance, ImageFilter, ImageDraw
import numpy as np

# Processing Functions

def resize_image(img, width, height):
    w = max(1, width)
    h = max(1, height)
    return img.resize((w, h))


def rotate_image(img, angle):
    return img.rotate(angle, expand=True)


def flip_image(img, direction='H'):
    if direction == 'H':
        return img.transpose(Image.FLIP_LEFT_RIGHT)
    elif direction == 'V':
        return img.transpose(Image.FLIP_TOP_BOTTOM)
    return img


def convert_grayscale(img):
    return img.convert("L")


def invert_colors(img):
    arr = np.array(img)
    arr = 255 - arr
    return Image.fromarray(arr)


def sepia_filter(img):
    img_rgb = img.convert("RGB")
    arr = np.array(img_rgb, dtype=float)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    arr[:, :, 0] = np.clip(0.393 * r + 0.769 * g + 0.189 * b, 0, 255)
    arr[:, :, 1] = np.clip(0.349 * r + 0.686 * g + 0.168 * b, 0, 255)
    arr[:, :, 2] = np.clip(0.272 * r + 0.534 * g + 0.131 * b, 0, 255)
    return Image.fromarray(arr.astype('uint8'))


def blur_filter(img):
    return img.filter(ImageFilter.BLUR)


def sharpen_filter(img):
    return img.filter(ImageFilter.SHARPEN)


def edge_filter(img):
    return img.filter(ImageFilter.FIND_EDGES)


def manual_threshold(img, val):
    gray = img.convert("L")
    arr = np.array(gray)
    thr = arr > val
    return Image.fromarray((thr * 255).astype('uint8'))


def otsu_threshold(img):
    gray = img.convert("L")
    arr = np.array(gray)
    pixel_array = arr.flatten()
    hist, bins = np.histogram(pixel_array, bins=256, range=(0, 256))
    probabilities = hist / pixel_array.size
    cum_sum_prob = np.cumsum(probabilities)
    cum_sum_mean = np.cumsum(probabilities * np.arange(256))
    global_mean = cum_sum_mean[-1]
    variance_numerator = (global_mean * cum_sum_prob - cum_sum_mean) ** 2
    variance_denominator = cum_sum_prob * (1 - cum_sum_prob)
    with np.errstate(divide='ignore', invalid='ignore'):
        variance = variance_numerator / variance_denominator
    optimal_threshold_index = np.argmax(variance)
    binary = arr > optimal_threshold_index
    return Image.fromarray((binary * 255).astype('uint8'))


def apply_brightness(img, fac):
    return ImageEnhance.Brightness(img).enhance(fac)


def apply_contrast(img, fac):
    return ImageEnhance.Contrast(img).enhance(fac)


def add_watermark(img, txt):
    img = img.copy()
    d = ImageDraw.Draw(img)
    d.text((50, 50), txt, fill="white")
    return img


# Tkinter App

class ImageEditor:

    FIXED_W = 350
    FIXED_H = 350

    def __init__(self, root):
        self.root = root
        self.root.title("Image Editor")
        self.root.geometry("1000x700")
        self.root.configure(bg="#222222")

        self.img = None
        self.orig_img = None
        self.root.rowconfigure(0, weight=1)

        self.root.columnconfigure(0, weight=3)
        self.root.columnconfigure(1, weight=2)

        # LEFT FRAME (Images)
        self.image_frame = tk.Frame(root, bg="#222222")
        self.image_frame.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)

        # RIGHT FRAME (Controls)
        self.control_frame = tk.Frame(root, bg="#111111")
        self.control_frame.grid(row=0, column=1, sticky="nsew", padx=10, pady=10)
        self.control_title = tk.Label(
            self.control_frame,
            text="Image Editor Controls",
            bg="#111111",
            fg="white",
            font=("Montserrat Bold", 14)
        )
        self.control_title.pack(pady=10)

        # Image Frames
        self.original_frame = tk.Frame(self.image_frame, width=self.FIXED_W, height=self.FIXED_H, bg="#333333")
        self.original_frame.pack(pady=5)
        self.original_frame.pack_propagate(False)

        self.original_label = tk.Label(self.original_frame, bg="#333333")
        self.original_label.pack(fill="both", expand=True)

        self.result_frame = tk.Frame(self.image_frame, width=self.FIXED_W, height=self.FIXED_H, bg="#333333")
        self.result_frame.pack(pady=5)
        self.result_frame.pack_propagate(False)

        self.result_label = tk.Label(self.result_frame, bg="#333333")
        self.result_label.pack(fill="both", expand=True)

        tk.Button(self.image_frame, text="Show Result", bg="#444444", fg="white",
                  command=self.show_result).pack(pady=5)

        self.create_controls()

    # Controls
    def create_controls(self):
        btn_font = ("Lato SemiBold", 10)

        tk.Button(self.control_frame, text="Upload Image", font=btn_font, bg="#444444",
                  fg="white", width=18, command=self.upload_image).pack(pady=5)

        self.width_var = tk.IntVar(value=350)
        self.height_var = tk.IntVar(value=350)
        self.angle_var = tk.IntVar(value=0)
        self.flip_var = tk.StringVar(value="None")
        self.filter_var = tk.StringVar(value="None")
        self.grayscale_var = tk.IntVar(value=0)
        self.threshold_var = tk.StringVar(value="None")
        self.threshold_val = tk.IntVar(value=128)
        self.brightness_var = tk.DoubleVar(value=1.0)
        self.contrast_var = tk.DoubleVar(value=1.0)
        self.watermark_var = tk.StringVar(value="")
        items = [
            ("Width", self.width_var),
            ("Height", self.height_var),
            ("Rotate", self.angle_var),
            ("Threshold Value", self.threshold_val),
            ("Brightness", self.brightness_var),
            ("Contrast", self.contrast_var),
            ("Watermark", self.watermark_var),
        ]

        for text, var in items:
            tk.Label(self.control_frame, text=text, bg="#111111", fg="white").pack()
            tk.Entry(self.control_frame, textvariable=var).pack()

        tk.Label(self.control_frame, text="Flip", bg="#111111", fg="white").pack()
        tk.OptionMenu(self.control_frame, self.flip_var, "None", "Horizontal", "Vertical").pack()

        tk.Label(self.control_frame, text="Filter", bg="#111111", fg="white").pack()
        tk.OptionMenu(self.control_frame, self.filter_var,
                      "None", "Blur", "Sharpen", "Edge Detection", "Invert", "Sepia").pack()

        tk.Checkbutton(self.control_frame, text="Grayscale",
                       variable=self.grayscale_var, bg="#111111", fg="white").pack()

        tk.Label(self.control_frame, text="Threshold", bg="#111111", fg="white").pack()
        tk.OptionMenu(self.control_frame, self.threshold_var, "None", "Manual", "Otsu").pack()

        tk.Button(self.control_frame, text="Apply Changes", bg="#444444",
                  fg="white", command=self.process_image).pack(pady=10)

        tk.Button(self.control_frame, text="Download Result", bg="#444444",
                  fg="white", command=self.download_image).pack(pady=10)

    # Image Handling

    def upload_image(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp")]
        )
        if file_path:
            self.img = Image.open(file_path).convert("RGB")
            self.orig_img = self.img.copy()
            self.show_image(self.orig_img, self.original_label)

    def download_image(self):
        if self.img is None:
            messagebox.showerror("Error", "No processed image to save!")
            return
        path = filedialog.asksaveasfilename(defaultextension=".png")
        if path:
            self.img.save(path)
            messagebox.showinfo("Saved", "Image saved successfully!")

    def show_result(self):
        if self.img:
            self.show_image(self.img, self.result_label)

    def show_image(self, img, label):
        img_resized = img.resize((self.FIXED_W, self.FIXED_H), Image.LANCZOS)
        tk_img = ImageTk.PhotoImage(img_resized)
        label.config(image=tk_img)
        label.image = tk_img

    # Processing

    def process_image(self):
        if self.orig_img is None:
            messagebox.showerror("Error", "Upload an image first!")
            return

        img = self.orig_img.copy()

        img = resize_image(img, self.width_var.get(), self.height_var.get())
        img = rotate_image(img, self.angle_var.get())

        if self.flip_var.get() == "Horizontal":
            img = flip_image(img, 'H')
        elif self.flip_var.get() == "Vertical":
            img = flip_image(img, 'V')

        f = self.filter_var.get()
        if f == "Blur": img = blur_filter(img)
        elif f == "Sharpen": img = sharpen_filter(img)
        elif f == "Edge Detection": img = edge_filter(img)
        elif f == "Invert": img = invert_colors(img)
        elif f == "Sepia": img = sepia_filter(img)

        if self.grayscale_var.get():
            img = convert_grayscale(img)

        if self.threshold_var.get() == "Manual":
            img = manual_threshold(img, self.threshold_val.get())
        elif self.threshold_var.get() == "Otsu":
            img = otsu_threshold(img)

        img = apply_brightness(img, self.brightness_var.get())
        img = apply_contrast(img, self.contrast_var.get())

        if self.watermark_var.get().strip():
            img = add_watermark(img, self.watermark_var.get().strip())

        # 🔥 FIX: Force grayscale AFTER brightness + contrast
        if self.grayscale_var.get():
            img = img.convert("L")

        self.img = img
        self.show_image(img, self.result_label)


# RUN APP 

if __name__ == "__main__":
    root = tk.Tk()
    app = ImageEditor(root)
    root.mainloop()
