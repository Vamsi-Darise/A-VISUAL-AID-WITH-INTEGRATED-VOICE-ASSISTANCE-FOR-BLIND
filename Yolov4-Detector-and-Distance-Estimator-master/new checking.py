

import imutils
from threading import Thread
from imutils.video import WebcamVideoStream
import cv2 as cv 
import numpy as np
import pyttsx3
import engineio

engine =pyttsx3.init()

# Distance constants 
KNOWN_DISTANCE = 45 #INCHES
PERSON_WIDTH = 16 #INCHES
MOBILE_WIDTH = 3.0 #INCHES
CLOCK_WIDTH = 11

#            0  1  2  3  4  5  6  7  8  9  10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63 64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79
EACH_WIDTH =[16,12,12,12,12,12,12,12,12,12,15,16,10,18, 5,8, 15,20,14,20,22,18,20,20,10,20,12,3, 12,12,12,15,10,8, 5, 5, 10,10,10,3, 4, 4, 1, 1, 1, 3, 2, 3, 4, 3, 4, 1, 2, 5, 5, 8, 16,20, 6,25,20,10,10,10, 2, 2, 9, 3,12,12,10,10,12, 8,11,12, 4,16,12,4]

EACH_WIDTH_in_rf =[367,288,288,288,288,288,288,288,288,288,360,367,240,432,120,192,360,480,336,480,528,432,480,480,240,480,288,72,288,288,288,360,240,192,120,120,240,240,240,72,96,96,24,24,24,72,48,72,96,72,96,24,48,120,120,192,384,480,144,600,480,240,240,240,48,48,216,72,288,288,240,240,288,192,264,288,96,367,288,96]

    
# Object detector constant 
CONFIDENCE_THRESHOLD = 0.4
NMS_THRESHOLD = 0.3

classes = {'person':0, 'bicycle':1, 'car':2, 'motorbike':3,'aeroplane':4, 
           'bus':5, 'train':6, 'truck':7, 'boat':8,'traffic light':9, 
           'fire hydrant':10, 'stop sign':11,'parking meter':12, 'bench':13, 
           'bird':14, 'cat':15, 'dog':16,'horse':17,  'sheep':18, 'cow':19, 
           'elephant':20, 'bear':21,'zebra':22, 'giraffe':23, 'backpack':24, 
           'umbrella':25, 'handbag':26,'tie':27, 'suitcase':28, 'frisbee':29,
           'skis':30, 'snowboard':31,'sports ball':32, 'kite':33, 
           'baseball bat':34, 'baseball glove':35,'skateboard':36, 
           'surfboard':37, 'tennis racket':38, 'bottle':39,'wine glass':40, 
           'cup':41, 'fork':42, 'knife':43, 'spoon':44, 'bowl':45,
           'banana':46, 'apple':47, 'sandwich':48, 'orange':49, 
           'broccoli':50, 'carrot':51, 'hot dog':52, 'pizza':53, 'donut':54, 
           'cake':55, 'chair':56, 'sofa':57, 'pottedplant':58, 'bed':59, 
           'diningtable':60, 'toilet':61, 'tvmonitor':62, 'laptop': 63, 
           'mouse':64, 'remote':65, 'keyboard':66, 'cell phone':67, 
           'microwave':68, 'oven':69, 'toaster':70, 'sink':71,
           'refrigerator':72, 'book':73, 'clock':74, 'vase':75, 
           'scissors':76, 'teddy bear':77, 'hair drier':78, 'toothbrush':79}

keys = []
for i in classes:
    keys.append(i)
    
# colors for object detected
COLORS = [(255,0,0),(255,0,255),(0, 255, 255), (255, 255, 0), (0, 255, 0), (255, 0, 0)]
GREEN =(0,255,0)
BLACK =(0,0,0)
# defining fonts 
FONTS = cv.FONT_HERSHEY_COMPLEX

# getting class names from classes.txt file 
class_names = []
with open("classes.txt", "r") as f:
    class_names = [cname.strip() for cname in f.readlines()]
#  setttng up opencv net
yoloNet = cv.dnn.readNet('yolov4-tiny.weights', 'yolov4-tiny.cfg')

yoloNet.setPreferableBackend(cv.dnn.DNN_BACKEND_CUDA)
yoloNet.setPreferableTarget(cv.dnn.DNN_TARGET_CUDA_FP16)

model = cv.dnn_DetectionModel(yoloNet)
model.setInputParams(size=(416, 416), scale=1/255, swapRB=True)

# object detector funciton /method
def object_detector(image):
    classes, scores, boxes = model.detect(image, CONFIDENCE_THRESHOLD, NMS_THRESHOLD)
    # creating empty list to add objects data
    data_list =[]
    for (classid, score, box) in zip(classes, scores, boxes):
        # define color of each, object based on its class id 
        color= COLORS[int(classid) % len(COLORS)]
    
        label = "%s : %f" % (class_names[classid], score)

        # draw rectangle on and label on object
        cv.rectangle(image, box, color, 2)
        cv.putText(image, label, (box[0], box[1]-14), FONTS, 0.5, color, 2)
        
        # getting the data 
        # 1: class name  2: object width in pixels, 3: position where have to draw text(distance)
        if classid >=0 and classid <=79: # person class id 
            data_list.append([class_names[classid], box[2], (box[0], box[1]-2), box])
        # if you want inclulde more classes then you have to simply add more [elif] statements here
        # returning list containing the object data. 
    return data_list

def focal_length_finder (measured_distance, real_width, width_in_rf):
    focal_length = (width_in_rf * measured_distance) / real_width

    return focal_length

# distance finder function 
def distance_finder(focal_length, real_object_width, width_in_frame):
    distance = (real_object_width * focal_length) / width_in_frame
    return distance

def center(rect):
    list1 = []
    """x1,y1 = (rect[0]+rect[2])/2,(rect[1]+rect[3])/2;
    if(x1>=495 and y1<=405):
        return "top-right"
    else:
        return "nothing"""
    
    (x, y) = (rect[0], rect[1])
    (w, h) = (rect[2], rect[3])
    
    centerX = round((2*x + w)/2) # x+(w/2)
    centerY = round((2*y + h)/2)
    #print(x,y,w,h,centerX,centerY)
    width,height = 800,800
    
   
    if centerX <= width/3:
        W_pos = "left "
    elif centerX <= (width/3 * 2):
        W_pos = "center "
    else:
        W_pos = "right "

    if centerY <= height/3:
        H_pos = "top "
    elif centerY <= (height/3 * 2):
        H_pos = "mid "
    else:
        H_pos = "bottom "
    #list1.append(H_pos + W_pos)
    return H_pos+W_pos
    
# reading the reference image from dir 
"""ref_person = cv.imread('ReferenceImages/image14.png')
ref_mobile = cv.imread('ReferenceImages/image4.png')
ref_clock = cv.imread('ReferenceImages/image_car.png')

mobile_data = object_detector(ref_mobile)
print(mobile_data)
mobile_width_in_rf = mobile_data[1][1]

person_data = object_detector(ref_person)
print(person_data)
person_width_in_rf = person_data[0][1]

clock_data = object_detector(ref_clock)
print(clock_data)
clock_width_in_rf = 264
#clock_data[0]

print(f"Person width in pixels : {person_width_in_rf} mobile width in pixel: {mobile_width_in_rf}")
"""

# finding focal length 
focal_length = []
for i in range(79):
    fl = focal_length_finder(KNOWN_DISTANCE, EACH_WIDTH[i] , EACH_WIDTH_in_rf[i])
    focal_length.append(fl)
    
    
class ThreadedCamera():
    def __init__(self, source = 0):

        self.capture = cv.VideoCapture(source)

        self.thread = Thread(target = self.update, args = ())
        self.thread.daemon = True
        self.thread.start()

        self.status = False
        self.frame  = None

    def update(self):
        while True:
            if self.capture.isOpened():
                (self.status, self.frame) = self.capture.read()
                self.frame = imutils.resize(self.frame,width=800)

    def grab_frame(self):
        if self.status:
            return self.frame
        return None  


if __name__ == '__main__':
    streamer = ThreadedCamera()

    while True:
        frame = streamer.grab_frame()
        if frame is not None:
            dic = {}
            string = ""
            data = object_detector(frame) 
            for d in data:
                #if(d[0] in keys):
                distance = distance_finder(focal_length[classes[d[0]]], EACH_WIDTH[classes[d[0]]] , d[1])
                x, y = d[2]
                dic[d[0]] = str(round(distance,2))
                p = center(d[3])
            
                cv.rectangle(frame, (x, y-3), (x+150, y+23),BLACK,-1 )
        
                cv.putText(frame, f'Dis: {round(distance,2)} inch', (x+5,y+13), FONTS, 0.48, GREEN, 2)
                for i in dic:
                    string += str(i)+ " at "+ p + str(dic[i])+"inches\n"
                    print(string)
                engine.say(string)
                engine.runAndWait()
        
            cv.imshow('frame',frame)
    
            key = cv.waitKey(1)
            if key ==ord('q'):
                break
    cv.destroyAllWindows()
        #cap.release()
        
"""cap = cv.VideoCapture(0)

while True:
    ret, frame = cap.read()
    frame = imutils.resize(frame, width=800)
    dic = {}
    string = ""
    data = object_detector(frame) 
    for d in data:
        #if(d[0] in keys):
        distance = distance_finder(focal_length[classes[d[0]]], EACH_WIDTH[classes[d[0]]] , d[1])
        x, y = d[2]
        dic[d[0]] = str(round(distance,2))
        p = center(d[3])
            
        cv.rectangle(frame, (x, y-3), (x+150, y+23),BLACK,-1 )
        
        cv.putText(frame, f'Dis: {round(distance,2)} inch', (x+5,y+13), FONTS, 0.48, GREEN, 2)
        for i in dic:
            string += str(i)+ " at "+ p + str(dic[i])+"inches\n"
            print(string)
        engine.say(string)
        engine.runAndWait()
        
    cv.imshow('frame',frame)
    
    key = cv.waitKey(1)
    if key ==ord('q'):
        break
cv.destroyAllWindows()
cap.release()"""

