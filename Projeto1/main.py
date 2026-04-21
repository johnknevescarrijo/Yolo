from ultralytics import YOLO 

import cv2 

#carregando modelo baixado do Colab

model=YOLO('best.pt')

# fonte teste
source='frame_001071.jpg'

results=model.predict(source,imgsz=1024,conf=0.15,iou=0.5)

for result in results:

    #Contagem de mascaras cada fruto segmentado

    total_frutos=len(result.masks) if result.masks is not None else 0

    print(f"Total de frutos contados:{total_frutos}")

    #exibir contagem na imagem

    annotated_frame=result.plot()
    cv2.putText(annotated_frame,f"Contagem:{total_frutos}",(50,50),
                cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)
    
    cv2.imshow("Contagem de cafe- YOLOv8",annotated_frame)
    cv2.waitKey(0) #Pressionar qualquer Tecla Para Fechar

cv2.destroyAllWindows()