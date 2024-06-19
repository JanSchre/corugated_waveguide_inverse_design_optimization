import glob, os, re, time
from PIL import Image
from tqdm import tqdm

# FAST VERSION WITHOUT PROGRESS BAR
# def make_gif(frame_folder):
#     start_time = time.time()  # Start the timer
#     images = glob.glob(f"{frame_folder}/*.png")
#
#     # Extract the numeric part of the filename, convert it to an integer, and sort based on it
#     sorted_images = sorted(images, key=lambda img: int(re.findall(r'\d+', os.path.splitext(os.path.basename(img))[0])[-1]))
#
#     frames = [Image.open(image) for image in tqdm(sorted_images, desc="Loading images")]
#     frame_one = frames[0]
#
#     with tqdm(total=len(frames), desc="Saving images") as pbar:
#         for i, frame in enumerate(frames):
#             frame.save(
#                 "D:/Documents/CFEL/Masterthesis/Local Code/Plots/optimization intermediat steps/Two_Bandgaps_BBO_17.06.24_1800s_wider_initial guess_v1/Two_Bandgaps_BBO_17.06.24_1800s_wider_initial guess_v1.gif",
#                 format="GIF", append_images=[frame] if i < len(frames) - 1 else None,
#                 save_all=True, duration=100, loop=0)
#             pbar.update(1)
#     end_time = time.time()  # End the timer
#     elapsed_time = end_time - start_time  # Calculate the elapsed time
#     print(f"The make_gif function took {elapsed_time} seconds to execute.")


def make_gif(frame_folder):
    images = glob.glob(f"{frame_folder}/*.png")

    # Extract the numeric part of the filename, convert it to an integer, and sort based on it
    sorted_images = sorted(images, key=lambda img: int(re.findall(r'\d+', os.path.splitext(os.path.basename(img))[0])[-1]))

    frames = [Image.open(image) for image in tqdm(sorted_images, desc="Loading images")]
    frame_one = frames[0]

    with tqdm(total=len(frames), desc="Saving images") as pbar:
        for i, frame in enumerate(frames):
            frame.save(
                "D:/Documents/CFEL/Masterthesis/Local Code/Plots/optimization intermediat steps/Two_Bandgaps_BBO_17.06.24_1800s_wider_initial guess_v1/Two_Bandgaps_BBO_17.06.24_1800s_wider_initial guess_v2.gif",
                format="GIF", append_images=[frame] if i < len(frames) - 1 else [],
                save_all=True, duration=100, loop=0)
            pbar.update(1)

if __name__ == "__main__":
    make_gif(
        "D:\Documents\CFEL\Masterthesis\Local Code\Plots\optimization intermediat steps\Two_Bandgaps_BBO_17.06.24_1800s_wider_initial guess_v1\intermediate steps")

