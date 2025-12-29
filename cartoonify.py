import cv2
import numpy as np

def quantize_image(img, k=8):
    Z = img.reshape((-1, 3))
    Z = np.float32(Z)

    # Define criteria and apply KMeans
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, labels, centers = cv2.kmeans(Z, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)

    centers = np.uint8(centers)
    quantized = centers[labels.flatten()]
    result = quantized.reshape(img.shape)
    return result

def cartoonify_image(img):
    # Resize image (optional)
    img = cv2.resize(img, (800, 800))

    # Step 1: Edge Detection
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 100, 200)
    kernel = np.ones((3, 3), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)
    edges_inv = cv2.bitwise_not(edges)
    edges_colored = cv2.cvtColor(edges_inv, cv2.COLOR_GRAY2BGR)

    # Step 2: Stylize Image
    stylized = cv2.stylization(img, sigma_s=150, sigma_r=0.25)

    # Step 3: Apply Color Quantization (makes it look more cartoon-like)
    quantized = quantize_image(stylized, k=8)

    # Step 4: Combine stylized & quantized image with edges
    cartoon = cv2.bitwise_and(quantized, edges_colored)

    return cartoon
