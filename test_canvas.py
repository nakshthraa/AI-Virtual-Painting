
import cv2
from modules.canvas import DrawingCanvas

canvas = DrawingCanvas()

canvas.draw_segment((100, 100), (300, 200))
canvas.set_color("cyan")
canvas.draw_segment((300, 200), (450, 100))

while True:
    cv2.imshow("AI Virtual Painting - Canvas Test", canvas.get_image())

    key = cv2.waitKey(1) & 0xFF

    if key == ord("c"):
        canvas.clear()

    elif key == ord("s"):
        canvas.save("output/canvas_test.png")
        print("Artwork saved!")

    elif key == ord("q"):
        break

cv2.destroyAllWindows()
