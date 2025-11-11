from PIL import ImageTk,Image
import PIL.Image
import io
from tkinter import *
import tkinter as tk
import numpy as np
from tensorflow.keras.models import load_model

import pyautogui


windo = Tk()
windo.configure(background='white')
windo.title("Digit Recognition")
# model = load_model('./training/MNIST_TF2.h5')
model = load_model('./training/MNIST_TF2.h5')

windo.geometry('1120x820')
windo.iconbitmap('./meta/wr.ico')
windo.resizable(0,0)


def destroy_widget(widget):
    widget.destroy()


def pred_digit():
    global no,no1
 # del   # ps = canvas.postscript(colormode='color')

    # use PIL to convert to PNG
 # del   # im1 = PIL.Image.open(io.BytesIO(ps.encode('utf-8')))

    # Get coordinates of the canvas area on the screen
    x = windo.winfo_rootx() + canvas.winfo_x()
    y = windo.winfo_rooty() + canvas.winfo_y()
    x1 = x + canvas.winfo_width()
    y1 = y + canvas.winfo_height()

    # Take a screenshot of that area
    im1 = pyautogui.screenshot(region=(x, y, x1 - x, y1 - y))

    # Resize and convert to grayscale
    img = im1.resize((28, 28)).convert('L')

    # Convert to numpy array and normalize
    img = np.array(img)
    img = img.reshape(1, 28, 28, 1)
    img = 1 - (img / 255.0)


    # Chatgpt code
    import cv2

    # Convert to OpenCV image
    img = (img * 255).astype('uint8')
    _, thresh = cv2.threshold(img, 10, 255, cv2.THRESH_BINARY_INV)

    # Find contours to center the digit
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        x, y, w, h = cv2.boundingRect(contours[0])
        digit = thresh[y:y + h, x:x + w]
        digit = cv2.resize(digit, (18, 18))
        new_img = np.zeros((28, 28), dtype=np.uint8)
        new_img[5:23, 5:23] = digit
        img = new_img.reshape(1, 28, 28, 1) / 255.0
    else:
        img = img.reshape(1, 28, 28, 1) / 255.0

    # Predict
    res = model.predict([img])[0]
    pred = np.argmax(res)
    acc = max(res)

    # Display the prediction
    no = tk.Label(windo, text='Predicted Digit is: ' + str(pred), width=34, height=1,
                  fg="white", bg="midnightblue", font=('times', 16, 'bold'))
    no.place(x=460, y=380)

    no1 = tk.Label(windo, text='Prediction Accuracy is: ' + str(acc), width=34, height=1,
                   fg="white", bg="red", font=('times', 16, 'bold'))
    no1.place(x=460, y=415)



    img = im1.resize((28,28))
    #convert rgb to grayscale
    img = img.convert('L')
    img = np.array(img)
    #reshaping to support our model input and normalizing
    img = img.reshape(1,28,28,1)
    img = img/255.0
    #predicting the class
    res = model.predict([img])[0]
    pred =  np.argmax(res)
    acc = max(res)
    no = tk.Label(windo, text='Predicted Digit is: '+str(pred), width=34, height=1,
                  fg="white", bg="midnightblue",
                  font=('times', 16, ' bold '))
    no.place(x=460, y=380)

    no1 = tk.Label(windo, text='Prediction Accuracy is: '+str(acc), width=34, height=1,
                   fg="white", bg="red",
                   font=('times', 16, ' bold '))
    no1.place(x=460, y=415)

def draw_digit(event):
#    canvas.configure(background="black")
    x = event.x
    y = event.y
    r = 6
    canvas.create_oval(x-r, y-r, x + r, y + r, fill='black')
    panel5.configure(state=NORMAL)

def clear_digit():
    panel5.configure(state=DISABLED)
    canvas.delete("all")
    try:
        no.destroy()
        no1.destroy()
    except:
        pass

im = PIL.Image.open('./meta/writing.jpg')
im =im.resize((311,283), PIL.Image.Resampling.LANCZOS)
wp_img = ImageTk.PhotoImage(im)
panel4 = Label(windo, image=wp_img,bg = 'white')
panel4.pack()
panel4.place(x=20, y=20)

panel5 = Button(windo,text = 'Predict Digit',state=DISABLED,command = pred_digit,width = 15,
                borderwidth=0,bg = 'midnightblue',fg = 'white',font = ('times',18,'bold'))
panel5.place(x=60, y=305)

panel6 = Button(windo,text = 'Clear Digit',width = 15,borderwidth=0,command = clear_digit,
                bg ='red',fg = 'white',font = ('times',18,'bold'))
panel6.place(x=60, y=355)

canvas = tk.Canvas(windo, width=405, height=280,highlightthickness=1,
                   highlightbackground="midnightblue", cursor="pencil")
canvas.grid(row=0, column=0, pady=2, sticky=W,)
canvas.place(x=460,y=90)
canvas.bind("<B1-Motion>", draw_digit)

lab = tk.Label(windo, text="Draw Digit", width=18, height=1, fg="white",
               bg="midnightblue", font=('times', 16, ' bold '))
lab.place(x=554, y=60)

windo.mainloop()