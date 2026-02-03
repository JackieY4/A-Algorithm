"""
Jackie Yang
Feb 18, 2025
A* Algorithm
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from queue import PriorityQueue
import matplotlib.animation as animation
import sys

np.set_printoptions(threshold=sys.maxsize)

def draw_obstacles(self):
        """Drawing static spherical obstacles"""
        # Tutorial behind 3d spheres: https://www.youtube.com/watch?v=DV4GjHH-fvc
        u = np.linspace(0, 2 * np.pi, 20)  # Angles for sphere
        v = np.linspace(0, np.pi, 10)

        for ox, oy, oz, radius in self:
            # Check if the obstacle overlaps with the start or goal
            # Generate sphere coordinates
            x = radius * np.outer(np.cos(u), np.sin(v)) + ox
            y = radius * np.outer(np.sin(u), np.sin(v)) + oy
            z = radius * np.outer(np.ones(np.size(u)), np.cos(v)) + oz

            # Plot the sphere
            ax.plot_surface(x, y, z, color='y', alpha=1)

        return 

#Code provided by Anthony Hani
def create_obstacle_matrix_from_sphere_centers(self, dimension):
    """ Populating obstacle matrix using sphere centers as reference points """

    # Define map dimensions
    map_dimension = dimension
    
    # Creating a 3D NumPy array initialized to True (obstacle-free)
    obstacle_array = np.zeros((map_dimension, map_dimension, map_dimension), dtype=int)

    for x_sphere_center, y_sphere_center, z_sphere_center, radius in self:
        # Iterating through a cube surrounding the sphere
        for x_in_sphere in range(max(0, x_sphere_center - radius), min(map_dimension, x_sphere_center + radius + 1)):
            for y_in_sphere in range(max(0, y_sphere_center - radius), min(map_dimension, y_sphere_center + radius + 1)):
                for z_in_sphere in range(max(0, z_sphere_center - radius), min(map_dimension, z_sphere_center + radius + 1)):
                    
                    # Checking if the point is inside the sphere using Euclidean distance
                    if np.linalg.norm([x_in_sphere - x_sphere_center, 
                                       y_in_sphere - y_sphere_center, 
                                       z_in_sphere - z_sphere_center]) <= radius:
                        # Mark as an obstacle
                        obstacle_array[x_in_sphere, y_in_sphere, z_in_sphere] = 1
    
    return obstacle_array

def heuristic(a, b):
    """Calculate Manhattan distance between three points."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1]) + abs (a[2] - b [2])

def animate(i):
    if i < len(path_history):
        x, y, z = path_history[i]
        ax.plot(x, y, z, marker='o', color='orange', markersize=1)
    if i == len(path_history) - 1 and path:
        px, py, pz = zip(*path)
        ax.plot(px, py, pz, marker='o', color='red', markersize=1, linewidth=2)

def aStar(grid, start, goal):
    count = 0
    rows, cols, height = grid.shape
    visited = PriorityQueue()
    visited.put((0, count, start))
    last_pos = {} #dictionary containing the previous node of the current node
    path_history = []

    g_score = {node: float("inf") for node in np.ndindex(grid.shape)}
    g_score[start] = 0

    f_score = {node: float("inf") for node in np.ndindex(grid.shape)}
    f_score[start] = heuristic(start, goal)

    inQueue = {start} #keep track of items in priorityqueue

    while not visited.empty():
        current = visited.get()[2] #gets coordinates of node
        inQueue.remove(current)

        #once path is found, create the path from start to finish
        if current == goal:
            path = []
            while current in last_pos:
                path.append(current)
                current = last_pos[current]
            path.append(start)
            print(f"Optimal path is {len(path)} units long.")
            return path[::-1], path_history  # Return reversed path
        #path_history.append(current)
        # contains all neighbors of a node, including diagonal neighbors
        for x, y, z in [
                        (1, 0, 0), (-1, 0, 0), 
                        (0, 1, 0), (0, -1, 0), 
                        (0, 0, 1), (0, 0, -1),
                        (1, 1, 0), (1, -1, 0), (-1, 1, 0), (-1, -1, 0),
                        (1, 0, 1), (1, 0, -1), (-1, 0, 1), (-1, 0, -1),
                        (0, 1, 1), (0, 1, -1), (0, -1, 1), (0, -1, -1),
                        (1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1),
                        (-1, 1, 1), (-1, 1, -1), (-1, -1, 1), (-1, -1, -1)]:
            neighbor = (current[0] + x, current[1] + y, current[2] + z)
            path_history.append(neighbor)
            if 0 <= neighbor[0] < rows and 0 <= neighbor[1] < cols and 0 <= neighbor[2] < height and grid[neighbor] == False:
                tempG = g_score[current] + 1
                if tempG < g_score[neighbor]:#if neighbor g score is higher, replace with tempg
                    if neighbor not in last_pos or tempG < g_score[neighbor]:  
                        last_pos[neighbor] = current #set parent node to current node

                    g_score[neighbor] = tempG
                    f_score[neighbor] = tempG + heuristic(neighbor, goal)
                    if neighbor not in inQueue:#add neighbor into the priority queue 
                        count += 1
                        visited.put((f_score[neighbor], count, neighbor))
                        inQueue.add(neighbor) #add to inqueue to remember that neighbor has been visited
    return None

# Grid size
rows, cols, height = 50, 50, 50

# Generate grid coordinates
x = np.arange(cols)
y = np.arange(rows)
z = np.arange(height)
obstacles = [(38, 18, 28, 2), (35, 21, 7, 5), (33, 31, 20, 4), (22, 31, 29, 5), (10, 28, 11, 4), (7, 29, 42, 2), 
             (14, 19, 38, 4), (41, 11, 24, 5), (43, 42, 25, 3), (21, 12, 7, 4), 
             (26, 26, 31, 3), (35, 39, 37, 5), (20, 11, 25, 4), (19, 20, 22, 3), (26, 39, 38, 3), (21, 26, 44, 5)]

# Randomly place obstacles
np.random.seed(42)  # For reproducibility
obstacle_probability = 0.0  # 20% chance of an obstacle
grid = create_obstacle_matrix_from_sphere_centers(obstacles, height)

# Ensure start and goal positions are not obstacles
start = (0, 0, 0)
goal = (rows - 1, cols - 1, height - 1)
grid[start] = 0
grid[goal] = 0

# Run A* search
path, path_history = aStar(grid, start, goal)

# Plot the grid in 3D
fig = plt.figure(figsize=(8, 8))
ax = fig.add_subplot(111, projection='3d')

# Plot obstacles
obs_x, obs_y, obs_z = np.where(grid == 1)
#ax.scatter(obs_x, obs_y, obs_z, c='black', marker='s', s=10, label="Obstacles")

# Plot start and goal
ax.scatter(start[1], start[0], start[2], c="green", s=200, label="Start")
ax.scatter(goal[1], goal[0], goal[2], c="red", s=200, label="Goal")
draw_obstacles(obstacles)

# Plot path if found
if path:
    path_x, path_y, path_z = zip(*path)
    ax.plot(path_x, path_y, path_z, color="blue", linewidth=1, marker="o", markersize=2, label="Path")

# Display settings

ax.set_xlabel("X Axis")
ax.set_ylabel("Y Axis")
ax.set_zlabel("Z Axis")
ax.set_xlim(0, rows)
ax.set_ylim(0, cols)
ax.set_zlim(0, height)
ax.legend()
ax.set_title("A* Pathfinding in 3D Space (Z=0)")

# Show plot
#ani = animation.FuncAnimation(fig, animate, frames=len(path_history) + 10, interval=500 ,save_count=50)
plt.show()
