# Development script written with ChatGPT assistance.
import cv2

image = cv2.imread("data/kaggle/Cars9.png")

if image is None:
    raise FileNotFoundError("Could not load Cars9.png")

print("Image shape:", image.shape)
plate = image[224:247, 164:272]
print("Plate shape:", plate.shape)
cv2.imshow("Cropped plate", plate)
cv2.waitKey(0)
cv2.destroyAllWindows()
