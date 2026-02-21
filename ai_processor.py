import cv2
import os
from ultralytics import YOLO

class AIProcessor:
    def __init__(self, model_name='yolov8n.pt'):
        print(f"--- Loading model {model_name}... ---")
        self.model = YOLO(model_name)

    def process_frames(self, input_folder, output_folder="annotated_frames"):
        if not os.path.exists(output_folder):
            os.makedirs(output_folder)
        
        # Also create a folder for YOLO labels (auto-annotation)
        labels_folder = os.path.join(output_folder, "labels")
        if not os.path.exists(labels_folder):
            os.makedirs(labels_folder)

        print(f"--- Processing frames in {input_folder} ---")
        
        frame_files = [f for f in os.listdir(input_folder) if f.endswith(('.jpg', '.jpeg', '.png'))]
        
        for frame_file in frame_files:
            img_path = os.path.join(input_folder, frame_file)
            results = self.model(img_path)
            
            # Save annotated image
            for result in results:
                # Save visual result
                result.save(filename=os.path.join(output_folder, f"annotated_{frame_file}"))
                
                # Save auto-annotation (YOLO format: class x_center y_center width height)
                # results[0].boxes contains the detections
                label_path = os.path.join(labels_folder, f"{os.path.splitext(frame_file)[0]}.txt")
                with open(label_path, 'w') as f:
                    for box in result.boxes:
                        class_id = int(box.cls[0])
                        coords = box.xywhn[0].tolist() # Normalized coordinates
                        line = f"{class_id} {' '.join(map(str, coords))}\n"
                        f.write(line)

        print(f"--- Finished! Results saved to: {os.path.abspath(output_folder)} ---")

if __name__ == "__main__":
    input_dir = "extracted_frames"
    if not os.path.exists(input_dir):
        print(f"Error: {input_dir} not found. Run frame extraction first.")
    else:
        processor = AIProcessor()
        processor.process_frames(input_dir)
