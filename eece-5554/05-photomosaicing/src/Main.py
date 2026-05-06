import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy import signal
from scipy.ndimage import maximum_filter, generate_binary_structure

# Harris corner detection function (as provided)
def harris(I, N=1000, **kwargs):
    param = {
        'disp': False,
        'N': N,
        'thresh': 0.01,
        'hsize': 3,
        'sigma': 0.5,
        'eig': False,
        'tile': [1,1],
        'mask': None,
        'fft': False,
    }
    param.update(kwargs)

    I = I.astype(np.float64)

    nr, nc = I.shape

    # Create gradient masks
    dx = np.array([[-1, 0, 1],
                   [-1, 0, 1],
                   [-1, 0, 1]], dtype=np.float64) / 3

    dy = dx.T

    # Calculate image gradients
    Ix = signal.convolve2d(I, dx, boundary='symm', mode='same')
    Iy = signal.convolve2d(I, dy, boundary='symm', mode='same')

    # Calculate gradient products
    IxIx = Ix * Ix
    IyIy = Iy * Iy
    IxIy = Ix * Iy

    # Smooth squared image gradients
    hsize = param['hsize']
    sigma = param['sigma']

    gmask = gaussian_kernel(hsize, sigma)

    if not param['fft']:
        IxIx = signal.convolve2d(IxIx, gmask, boundary='symm', mode='same')
        IyIy = signal.convolve2d(IyIy, gmask, boundary='symm', mode='same')
        IxIy = signal.convolve2d(IxIy, gmask, boundary='symm', mode='same')
    else:
        # Perform convolution in frequency domain
        m = IxIx.shape[0] + gmask.shape[0] - 1
        n = IxIx.shape[1] + gmask.shape[1] - 1
        G = np.fft.fft2(gmask, s=(m,n))
        IxIx = np.real(np.fft.ifft2(np.fft.fft2(IxIx, s=(m,n)) * G))
        IyIy = np.real(np.fft.ifft2(np.fft.fft2(IyIy, s=(m,n)) * G))
        IxIy = np.real(np.fft.ifft2(np.fft.fft2(IxIy, s=(m,n)) * G))
        # Keep 'same' portion
        w = (hsize - 1) // 2  # hsize is assumed to be odd
        IxIx = IxIx[w:w+nr, w:w+nc]
        IyIy = IyIy[w:w+nr, w:w+nc]
        IxIy = IxIy[w:w+nr, w:w+nc]

    # Calculate the eigenvalues
    B = IxIx + IyIy
    sqrt_term = np.sqrt(np.maximum(B**2 - 4*(IxIx * IyIy - IxIy**2), 0))
    lambda1 = (B + sqrt_term) / 2
    lambda2 = (B - sqrt_term) / 2

# Corner response function
    R = lambda1 * lambda2 - 0.04 * (lambda1 + lambda2)**2

    # Apply mask if provided
    if param['mask'] is not None:
        mask = param['mask']
        if mask.shape != R.shape:
            raise ValueError("Mask must be the same size as the image.")
    else:
        mask = np.ones_like(R, dtype=bool)

    # Find local maxima
    neighborhood = generate_binary_structure(2, 2)
    local_max = (R == maximum_filter(R, footprint=neighborhood))
    Maxima = (local_max & mask)
    Maxima_R = Maxima * R

    # Get indices where Maxima > thresh
    indices = np.argwhere(Maxima_R > param['thresh'])
    m_values = Maxima_R[indices[:,0], indices[:,1]]

    # Sort interest points by response function
    sorted_indices = np.argsort(m_values)
    # Flip so largest response points are first
    sorted_indices = sorted_indices[::-1]

    i = indices[sorted_indices,0]
    j = indices[sorted_indices,1]
    m = m_values[sorted_indices]

    # Process image regionally
    tile = param['tile']
    if tile[0] > 1 and tile[1] > 1:
        ii = []
        jj = []
        mm = []
        Npts_per_region = int(round(param['N'] / (tile[0]*tile[1])))
        xx = np.round(np.linspace(0, nc, tile[1]+1)).astype(int)
        yy = np.round(np.linspace(0, nr, tile[0]+1)).astype(int)
        for pp in range(1, len(xx)):
            idx = np.where((j >= xx[pp-1]) & (j < xx[pp]))[0]
            for qq in range(1, len(yy)):
                idy = np.where((i >= yy[qq-1]) & (i < yy[qq]))[0]
                ind = np.intersect1d(idx, idy)
                ind = ind[:min(len(ind), Npts_per_region)]
                ii.extend(i[ind])
                jj.extend(j[ind])
                mm.extend(m[ind])
        ii = np.array(ii)
        jj = np.array(jj)
        mm = np.array(mm)
    else:
        ii = i[:param['N']]
        jj = j[:param['N']]
        mm = m[:param['N']]

    if param['disp']:
        # Overlay corner points on original image
        plt.figure()
        plt.imshow(I, cmap='gray')
        plt.plot(jj, ii, 'y+')
        plt.show()

    return ii, jj, mm

def gaussian_kernel(size, sigma):
    """Generate a 2D Gaussian kernel."""
    size = int(size)
    x, y = np.mgrid[-(size//2):(size//2)+1, -(size//2):(size//2)+1]
    g = np.exp(-(x**2 + y**2)/(2*sigma**2))
    return g / g.sum()

def load_images(path):
    images = []
    for filename in sorted(os.listdir(path)):
        if filename.endswith('.jpg') or filename.endswith('.png'):
            img = cv2.imread(os.path.join(path, filename))
            if img is not None:
                # Resize the image to 800x800
                img_resized = cv2.resize(img, (1080, 1080))
                images.append(img_resized)
    return images

def detect_and_compute_keypoints(img):
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Harris corner detection
    corners_y, corners_x, response_values = harris(gray, N=N_value, disp = True, thresh=1)

    # Create ORB keypoints from Harris corner points
    keypoints = [cv2.KeyPoint(x=float(x), y=float(y), size=1) for x, y in zip(corners_x, corners_y)]

    # Use ORB to compute descriptors
    orb = cv2.ORB_create()
    keypoints, descriptors = orb.compute(img, keypoints)

    return keypoints, descriptors

def match_features(descriptors1, descriptors2):
    # Create a BFMatcher object with Hamming norm
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches = bf.knnMatch(descriptors1, descriptors2, k=2)
    
    # Apply ratio test
    good_matches = [m for m, n in matches if m.distance < 0.75 * n.distance]
    return good_matches

def stitch_images(img1, img2, kp1, kp2, matches):
    img1_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    img2_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

    # Compute homography matrix using RANSAC
    H, mask = cv2.findHomography(img1_pts, img2_pts, cv2.RANSAC, 5.0)

    # Get the dimensions of the images
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]

    # Calculate the size of the output image
    points1 = np.float32([[0, 0], [0, h1 - 1], [w1 - 1, h1 - 1], [w1 - 1, 0]]).reshape(-1, 1, 2)
    points2 = np.float32([[0, 0], [0, h2 - 1], [w2 - 1, h2 - 1], [w2 - 1, 0]]).reshape(-1, 1, 2)
    
    # Get the corners of the images after warping
    points2_transformed = cv2.perspectiveTransform(points2, H)
    
    # Combine the points to get the bounding box
    all_points = np.concatenate((points1, points2_transformed), axis=0)
    [x_min, y_min] = np.int32(all_points.min(axis=0).ravel())  # Get min x, y
    [x_max, y_max] = np.int32(all_points.max(axis=0).ravel())  # Get max x, y
    
    # Calculate the translation matrix to shift the image to the positive quadrant
    translation_dist = [-x_min, -y_min ]
    H_translation = np.array([[1, 0, translation_dist[0]], [0, 1, translation_dist[1]], [0, 0, 1]], dtype=np.float32)

    # Warp both images to the new canvas
    stitched_image = cv2.warpPerspective(img1, H_translation.dot(H), (x_max - x_min, y_max - y_min))
    
    # Check the dimensions of the warped image
    img2_warped = cv2.warpPerspective(img2, H_translation, (x_max - x_min, y_max - y_min))

    # Place the warped img2 into the stitched image
    stitched_image = np.maximum(stitched_image, img2_warped)  # Simple blending

    return stitched_image

def crop_black_borders(image):
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Find all non-black pixels
    coords = cv2.findNonZero(gray)
    x, y, w, h = cv2.boundingRect(coords)  # Find minimum spanning rectangle

    # Crop the image to this rectangle
    cropped_image = image[y:y+h, x:x+w]
    return cropped_image

def create_panorama(images, N_value):
    stitched_image = images[0]
    for i in range(1, len(images)):
        print(f"Stitching image {i-1} and {i}...")
        
        # Detect and compute keypoints and descriptors for each image
        keypoints1, descriptors1 = detect_and_compute_keypoints(stitched_image)
        keypoints2, descriptors2 = detect_and_compute_keypoints(images[i])

        # Match features
        matches = match_features(descriptors1, descriptors2)
        print(f"Number of good matches between stitched image and image {i}: {len(matches)}")

        # Visualize matches
        match_img = cv2.drawMatches(stitched_image, keypoints1, images[i], keypoints2, matches, None,
                                    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        
        # Display matches using matplotlib
        plt.figure(figsize=(10, 5))
        plt.imshow(cv2.cvtColor(match_img, cv2.COLOR_BGR2RGB))
        plt.title(f"Feature Matches Between Image {i-1} and Image {i}")
        plt.axis('off')
        plt.show()
        
        # Stitch the images
        stitched_image = stitch_images(stitched_image, images[i], keypoints1, keypoints2, matches)
    
    # Crop any black borders from the final panorama
    stitched_image = crop_black_borders(stitched_image)
    return stitched_image


# Main execution
if __name__ == "__main__":
    # List of paths to different directories containing images
    paths = [
        "C:\\Users\\mayan\\Desktop\\ImageStitching\\data4",  # Update this with your first directory path
        "C:\\Users\\mayan\\Desktop\\ImageStitching\\data2",  # Update this with your second directory path
        "C:\\Users\\mayan\\Desktop\\ImageStitching\\data3"   # Update this with your third directory path
    ]

    for idx, path in enumerate(paths):
        print(f"Processing panorama for path {idx+1}: {path}")
        
        # Set the N value based on the dataset index
        N_value = 5000  # Default N value
        if idx == 2:    # Change N value only for the third dataset (index 2)
            N_value = 5000  # Adjust this value as needed

        # Load images from the specified path
        images = load_images(path)
        
        if images:
            print("Images loaded successfully!")
            
            # Modify create_panorama to pass N_value for Harris detection
            panorama = create_panorama(images, N_value)
            
            # Display the panorama using matplotlib
            plt.figure(figsize=(10, 10))
            plt.imshow(cv2.cvtColor(panorama, cv2.COLOR_BGR2RGB))
            plt.title(f"Panorama {idx+1}")
            plt.axis('off')  # Hide axes
            plt.show()
        else:
            print(f"No images found in the specified directory: {path}")
