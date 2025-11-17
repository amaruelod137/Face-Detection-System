import argparse
import imageio


def gif2jpg(gif_path, jpg_path):
    """Convert a GIF to a JPG.

    Args:
        gif_path (str): The path to the input GIF.
        jpg_path (str): The path to the output JPG.
    """
    with imageio.get_reader(gif_path) as reader:
        imageio.imwrite(f"{jpg_path}.jpg", reader.get_data(0))
    print(f"Result saved to {jpg_path}.jpg")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="GIF to JPG Converter")
    parser.add_argument("gif_path", type=str, help="Path to the input GIF")
    parser.add_argument("jpg_path", type=str, help="Path to the output JPG")
    args = parser.parse_args()

    gif2jpg(args.gif_path, args.jpg_path)
