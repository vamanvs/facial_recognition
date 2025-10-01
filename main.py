import tkinter as tk
import cv2
import os
import csv
import numpy as np
from PIL import Image, ImageTk
import pandas as pd
import tkinter.font as font
from pathlib import Path

window = tk.Tk()
window.title("Face Recognition System")
window.configure(background='white')

# Title Label
message = tk.Label(window, text="Face-Recognition-System",
                   bg="green", fg="white", width=50,
                   height=3, font=('times', 30, 'bold'))
message.place(x=200, y=20)

# ID Entry Field
lbl = tk.Label(window, text="No.",
               width=20, height=2, fg="green",
               bg="white", font=('times', 15, ' bold ')) 
lbl.place(x=400, y=200)

txt = tk.Entry(window, width=20, bg="white",
               fg="green", font=('times', 15, ' bold ')) 
txt.place(x=700, y=215)

# Name Entry Field
lbl2 = tk.Label(window, text="Name",
                width=20, fg="green", bg="white",
                height=2, font=('times', 15, ' bold ')) 
lbl2.place(x=400, y=300)

txt2 = tk.Entry(window, width=20,
                bg="white", fg="green",
                font=('times', 15, ' bold ')) 
txt2.place(x=700, y=315)

# Function to Check if input is a number
def is_number(s):
    try:
        float(s)
        return True
    except ValueError:
        pass

    try:
        import unicodedata
        unicodedata.numeric(s)
        return True
    except (TypeError, ValueError):
        pass

    return False

# Ensure necessary directories exist
def ensure_directories():
    user_details_dir = 'UserDetails'
    training_image_dir = 'TrainingImage'
    training_image_label_dir = 'TrainingImageLabel'
    unknown_images_dir = 'ImagesUnknown'

    # Create directories if they do not exist
    for directory in [user_details_dir, training_image_dir, training_image_label_dir, unknown_images_dir]:
        if not os.path.exists(directory):
            os.makedirs(directory)

# Capture Images Function
def TakeImages():
    ensure_directories()  # Ensure necessary directories are created
    Id = txt.get()
    name = txt2.get()

    # Check if ID is numeric and name is alphabetical
    if is_number(Id) and name.isalpha():
        cam = cv2.VideoCapture(0)
        harcascadePath = "C:/Users/vaman/Downloads/haarcascade_frontalface_default.xml"  # Update path
        
        if not os.path.exists(harcascadePath):
            print(f"Error: Haar Cascade file not found at path: {harcascadePath}")
            exit()

        detector = cv2.CascadeClassifier(harcascadePath)
        sampleNum = 0

        while True:
            ret, img = cam.read()
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = detector.detectMultiScale(gray, 1.3, 5)

            for (x, y, w, h) in faces:
                cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)
                sampleNum = sampleNum + 1
                cv2.imwrite("TrainingImage/" + name + "." + Id + '.' + str(sampleNum) + ".jpg", gray[y:y + h, x:x + w])
                cv2.imshow('frame', img)

            if cv2.waitKey(100) & 0xFF == ord('q'):
                break
            elif sampleNum >= 60:  # Minimum of 60 images
                break

        cam.release()
        cv2.destroyAllWindows()

        # Check if images are saved properly
        if sampleNum >= 60:
            res = f"Images Saved for ID : {Id} Name : {name}"
            row = [Id, name]
            with open('UserDetails/UserDetails.csv', 'a+') as csvFile:
                writer = csv.writer(csvFile)
                writer.writerow(row)
            csvFile.close()
        else:
            res = "Please capture at least 60 images."
        message.configure(text=res)
    else:
        if is_number(Id):
            res = "Enter Alphabetical Name"
            message.configure(text=res)
        if name.isalpha():
            res = "Enter Numeric Id"
            message.configure(text=res)

# Train Images Function
def TrainImages():
    trainer_path = "C:/Users/vaman/Downloads/train.yml"  # Update this to your desired path for the model
    
    # Ensure the directory exists
    trainer_dir = os.path.dirname(trainer_path)
    if not os.path.exists(trainer_dir):
        os.makedirs(trainer_dir)  # Create directory if not exists

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    harcascadePath = "C:/Users/vaman/Downloads/haarcascade_frontalface_default.xml"  # Update path
    
    if not os.path.exists(harcascadePath):
        print(f"Error: Haar Cascade file not found at path: {harcascadePath}")
        exit()

    detector = cv2.CascadeClassifier(harcascadePath)

    # Get images and labels for training
    faces, Id = getImagesAndLabels("TrainingImage")

    # Check if there are enough images
    if len(faces) < 1:
        res = "Not enough images for training."
        message.configure(text=res)
        return

    # Train the recognizer
    recognizer.train(faces, np.array(Id))
    
    # Save the trained model
    try:
        recognizer.save(trainer_path)
        print(f"Model saved as: {trainer_path}")  # Debugging output
        res = "Image Trained"
        message.configure(text=res)
    except Exception as e:
        print(f"Error saving model: {e}")
        message.configure(text="Error saving the trained model. Check permissions.")

# Get Images and Labels Function
def getImagesAndLabels(path):
    imagePaths = [os.path.join(path, f) for f in os.listdir(path)]
    faces = []
    Ids = []

    for imagePath in imagePaths:
        pilImage = Image.open(imagePath).convert('L')
        imageNp = np.array(pilImage, 'uint8')
        
        # Assuming the file name is like "Name.Id.jpg"
        Id = int(os.path.split(imagePath)[-1].split(".")[1])  # Extracting ID from file name

        faces.append(imageNp)
        Ids.append(Id)
    return faces, Ids

# Track Images (Face Recognition) Function
def TrackImages():
    model_path = "C:/Users/vaman/Downloads/train.yml"  # Update path to the trained model
    
    if not os.path.exists(model_path):
        print(f"Error: Model file not found! Please train the model first.")
        message.configure(text="Model file not found! Please train first.")
        return

    print(f"Loading model from: {model_path}")

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(model_path)
    harcascadePath = "C:/Users/vaman/Downloads/haarcascade_frontalface_default.xml"  # Update path
    
    if not os.path.exists(harcascadePath):
        print(f"Error: Haar Cascade file not found at path: {harcascadePath}")
        exit()

    faceCascade = cv2.CascadeClassifier(harcascadePath)
    df = pd.read_csv("UserDetails/UserDetails.csv", header=None)
    
    # Debugging: Print the first few rows to verify the content of the CSV
    print("Loaded UserDetails CSV:")
    print(df.head())  # Check columns and data

    cam = cv2.VideoCapture(0)

    if not cam.isOpened():
        print("Error: Could not open webcam.")
        message.configure(text="Error: Could not open webcam.")
        return

    font = cv2.FONT_HERSHEY_SIMPLEX

    try:
        while True:
            ret, im = cam.read()
            if not ret:
                print("Error: Failed to capture image.")
                break

            gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            faces = faceCascade.detectMultiScale(gray, 1.2, 5)

            for (x, y, w, h) in faces:
                cv2.rectangle(im, (x, y), (x + w, y + h), (225, 0, 0), 2)
                Id, conf = recognizer.predict(gray[y:y + h, x:x + w])

                # Debugging: Print the ID and confidence level
                print(f"Predicted ID: {Id}, Confidence: {conf}")

                if(conf < 50):
                    # Check if 'Id' exists in the DataFrame columns
                    # Since Id and Name are consecutive, access them properly
                    name_row = df[df[0] == Id]  # Find the row where the ID matches
                    if not name_row.empty:
                        aa = name_row.iloc[0, 1]  # The name is in the second column (index 1)
                        print(f"Matching Name: {aa}")  # Debugging: See if the name is found
                        tt = str(Id) + "-" + aa
                    else:
                        tt = str(Id) + "-Unknown"
                else:
                    Id = 'Unknown'
                    tt = str(Id)

                # Capture unknown images if confidence > 75
                if(conf > 75):
                    noOfFile = len(os.listdir("ImagesUnknown")) + 1
                    cv2.imwrite("ImagesUnknown/Image" + str(noOfFile) + ".jpg", im[y:y + h, x:x + w])

                # Display the name on the image
                cv2.putText(im, str(tt), (x, y + h), font, 1, (255, 255, 255), 2)
            
            cv2.imshow('im', im)

            if cv2.waitKey(1) == ord('q'):
                break

    except Exception as e:
        print(f"Error during face recognition: {e}")
        message.configure(text="Error during face recognition.")
    
    finally:
        # Always release the camera and destroy windows
        cam.release()
        cv2.destroyAllWindows()

# Quit Function
def quit_application():
    window.quit()

# GUI Buttons
takeImg = tk.Button(window, text="Take Images", width=20, fg="black", bg="green", command=TakeImages, font=('times', 15, 'bold'))
takeImg.place(x=200, y=400)

trainImg = tk.Button(window, text="Train Images", width=20, fg="black", bg="green", command=TrainImages, font=('times', 15, 'bold'))
trainImg.place(x=500, y=400)

trackImg = tk.Button(window, text="Track Images", width=20, fg="black", bg="green", command=TrackImages, font=('times', 15, 'bold'))
trackImg.place(x=800, y=400)

# Quit Button
quit_button = tk.Button(window, text="Quit", command=quit_application, fg="white", bg="red", width=20, height=3, activebackground="Red", font=('times', 15, 'bold'))
quit_button.place(x=500, y=500)

window.mainloop()
