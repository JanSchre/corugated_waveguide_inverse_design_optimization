using Images, ImageMagick, FileIO

function create_gif_from_pngs(folder_path::String, output_path::String)
    # Get all PNG files from the folder
    png_files = readdir(folder_path, join=true)
    png_files = filter(f -> occursin(r"\.png$", f), png_files)
    println("Found $(length(png_files)) PNG files to process.")

    # Load images, and clamp values to valid range
    images = [load(file) for file in png_files]
    images = [map(clamp01nan, img) for img in images]

    # Sort images by file name to maintain sequence
    sort!(images, by = filename -> parse(Int, match(r"(\d+)", basename(filename)).match))

    # Create a GIF
    println("Creating GIF...")
    gif_path = joinpath(output_path, "animation.gif")
    try
        save(gif_path, images, fps=10)  # Adjust fps to change the speed of the GIF
    catch e
        println("An error occurred while saving the GIF: $e")
    end
    println("GIF created at: $gif_path")
end

# Example usage:
folder_path = "D:/Documents/CFEL/Masterthesis/Local Code/Plots/optimization intermediat steps/Triple BBO 16.06.24 3000s/intermediates"  # Replace with your PNG folder path
output_path = "D:/Documents/CFEL/Masterthesis/Local Code/Plots/optimization intermediat steps/Triple BBO 16.06.24 3000s"         # Replace with your desired output path
create_gif_from_pngs(folder_path, output_path)
