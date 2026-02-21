import cv2
import os

def extract_frames(video_path, num_frames):
    # Create output directory
    output_folder = "extracted_frames"
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise Exception(f"Failed to open video file: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames <= 0:
        cap.release()
        raise Exception("Video has no frames or could not read frame count.")
    
    if num_frames <= 0:
        cap.release()
        raise Exception("Number of frames to extract must be greater than 0.")

    if total_frames < num_frames:
        print(f"Warning: Video only has {total_frames} frames. Extracting all.")
        num_frames = total_frames

    # Calculate interval to get exactly n frames
    interval = max(1, total_frames // num_frames)
    
    count = 0
    extracted_count = 0

    print(f"--- Extracting {num_frames} frames to: {os.path.abspath(output_folder)} ---")

    while cap.isOpened() and extracted_count < num_frames:
        ret, frame = cap.read()
        if not ret:
            break
        
        if count % interval == 0:
            frame_name = os.path.join(output_folder, f"frame_{extracted_count}.jpg")
            cv2.imwrite(frame_name, frame)
            extracted_count += 1
        
        count += 1

    cap.release()
    
    return os.path.abspath(output_folder)

if __name__ == "__main__":
    video_path = input("Enter the path to the video file: ")
    n = int(input("How many frames do you want to extract? "))

    try:
        final_location = extract_frames(video_path, n)
        print("\n" + "="*30)
        print(f"SUCCESS! Frames saved at:\n{final_location}")
        print("="*30)

        run_ai = input("\nDo you want to run AI auto-annotation on these frames? (y/n): ").lower()
        if run_ai == 'y':
            from ai_processor import AIProcessor
            processor = AIProcessor()
            processor.process_frames("extracted_frames")
            
    except Exception as e:
        print(f"An error occurred: {e}")
