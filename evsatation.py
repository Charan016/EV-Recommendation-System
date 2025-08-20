import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score
import tkinter as tk
from tkinter import messagebox, ttk
from tkintermapview import TkinterMapView
from geopy.geocoders import Nominatim
from geopy.distance import geodesic
from PIL import Image, ImageTk
import os
import math

class EVStationRecommender:
    def __init__(self):
        self.load_and_preprocess_data()
        self.train_model()
        self.setup_gui()

    def load_and_preprocess_data(self):
        """Load and preprocess the data with enhanced features"""
        # Load dataset
        self.df = pd.read_csv("ev-charging-stations-india.csv")
        
        # Clean column names
        self.df.columns = self.df.columns.str.strip().str.lower().str.replace(' ', '_')
        if 'lattitude' in self.df.columns:
            self.df.rename(columns={'lattitude': 'latitude'}, inplace=True)
        
        # Convert coordinates to numeric
        self.df['latitude'] = pd.to_numeric(self.df['latitude'], errors='coerce')
        self.df['longitude'] = pd.to_numeric(self.df['longitude'], errors='coerce')
        
        # Drop missing values
        self.df = self.df.dropna(subset=['latitude', 'longitude'])
        
        # Create enhanced features
        self.create_features()
        
        # Prepare features for model
        self.features = [
            'latitude', 'longitude', 'station_density',
            'distance_from_city', 'charging_points',
            'accessibility_score', 'population_density'
        ]
        
        # Create target variable (synthetic data for demonstration)
        self.create_target_variable()
        
        # Scale features
        self.scaler = StandardScaler()
        self.X = self.df[self.features].values
        self.X_scaled = self.scaler.fit_transform(self.X)

    def create_features(self):
        """Create enhanced features for better prediction"""
        # 1. Station Density (number of stations within 50km radius)
        self.df['station_density'] = self.calculate_station_density()
        
        # 2. Distance from nearest major city
        self.df['distance_from_city'] = self.calculate_distance_from_cities()
        
        # 3. Number of charging points (synthetic data)
        self.df['charging_points'] = np.random.randint(2, 10, size=len(self.df))
        
        # 4. Accessibility score (based on proximity to main roads - synthetic)
        self.df['accessibility_score'] = np.random.uniform(0, 1, size=len(self.df))
        
        # 5. Population density score (synthetic)
        self.df['population_density'] = np.random.uniform(0, 1, size=len(self.df))

    def create_target_variable(self):
        """Create synthetic target variable based on features"""
        # Combine features to create a realistic station score
        self.df['station_score'] = (
            0.3 * self.df['station_density'] / self.df['station_density'].max() +
            0.2 * (1 - self.df['distance_from_city'] / self.df['distance_from_city'].max()) +
            0.2 * self.df['charging_points'] / 10 +
            0.15 * self.df['accessibility_score'] +
            0.15 * self.df['population_density']
        )
        self.y = self.df['station_score'].values

    def train_model(self):
        """Train the ML model with enhanced features"""
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            self.X_scaled, self.y, test_size=0.3, random_state=42
        )
        
        # Initialize and train model
        self.model = GradientBoostingRegressor(
            n_estimators=50,
            learning_rate=0.05,
            max_depth=2,
            random_state=42
        )
        
        self.model.fit(X_train, y_train)
        
        from sklearn.model_selection import cross_val_score
        cv_scores = cross_val_score(self.model, self.X_scaled, self.y, cv=5, scoring='r2')
        print("Cross-Validation R² Scores:", cv_scores)
        print("Average CV R²:", cv_scores.mean())

        # Evaluate model
        y_pred = self.model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        print(f"Model Performance:")
        print(f"Mean Squared Error: {mse:.4f}")
        print(f"R² Score: {r2:.4f}")
        
        # Feature importance
        importance = dict(zip(self.features, self.model.feature_importances_))
        print("\nFeature Importance:")
        for feat, imp in sorted(importance.items(), key=lambda x: x[1], reverse=True):
            print(f"{feat}: {imp:.4f}")

    def predict_best_stations(self, src_coords, dest_coords, total_distance):
        """Predict best stations using ML model with even distribution along route"""
        # Increase the boundary margin for better coverage
        margin = 1.0  # Increased from 0.5 to 1.0 degree
        filtered_stations = self.df[
            (self.df["latitude"] > min(src_coords[0], dest_coords[0]) - margin) &
            (self.df["latitude"] < max(src_coords[0], dest_coords[0]) + margin) &
            (self.df["longitude"] > min(src_coords[1], dest_coords[1]) - margin) &
            (self.df["longitude"] < max(src_coords[1], dest_coords[1]) + margin)
        ].copy()
        
        if filtered_stations.empty:
            return []
        
        # Calculate route-specific features
        filtered_stations['route_deviation'] = filtered_stations.apply(
            lambda row: self.calculate_deviation(
                (row['latitude'], row['longitude']), 
                src_coords, 
                dest_coords
            ), axis=1
        )
        
        filtered_stations['distance_from_start'] = filtered_stations.apply(
            lambda row: geodesic(src_coords, (row['latitude'], row['longitude'])).kilometers, 
            axis=1
        )
        
        # Calculate percentage along route
        filtered_stations['route_percentage'] = (filtered_stations['distance_from_start'] / total_distance) * 100
        
        # Filter stations that are too far from the route
        max_deviation = 50  # Maximum 50km deviation from route
        filtered_stations = filtered_stations[filtered_stations['route_deviation'] <= max_deviation]
        
        if filtered_stations.empty:
            return []
        
        # Prepare features for prediction
        X_pred = filtered_stations[self.features].values
        X_pred_scaled = self.scaler.transform(X_pred)
        
        # Get model predictions
        predictions = self.model.predict(X_pred_scaled)
        filtered_stations['ml_score'] = predictions
        
        # Divide route into segments
        num_stations = 5  # Increased from 3 to 5 stations
        segment_size = 100 / num_stations
        selected_stations = []
        
        for i in range(num_stations):
            segment_start = i * segment_size
            segment_end = (i + 1) * segment_size
            
            # Get stations in this segment
            segment_stations = filtered_stations[
                (filtered_stations['route_percentage'] >= segment_start) &
                (filtered_stations['route_percentage'] < segment_end)
            ].copy()
            
            if not segment_stations.empty:
                # Calculate final score for segment stations
                segment_stations['final_score'] = (
                    0.6 * segment_stations['ml_score'] / segment_stations['ml_score'].max() -
                    0.4 * segment_stations['route_deviation'] / segment_stations['route_deviation'].max()
                )
                
                # Select best station in segment
                best_station = segment_stations.nlargest(1, 'final_score').iloc[0]
                selected_stations.append({
                    'name': best_station['name'] if 'name' in best_station else f'Station {len(selected_stations)+1}',
                    'latitude': best_station['latitude'],
                    'longitude': best_station['longitude'],
                    'distance_from_start': best_station['distance_from_start'],
                    'route_deviation': best_station['route_deviation'],
                    'charging_points': best_station['charging_points'],
                    'ml_score': best_station['ml_score']
                })
        
        # Sort stations by distance from start
        selected_stations.sort(key=lambda x: x['distance_from_start'])
        
        # Return only stations that maintain minimum spacing
        final_stations = []
        min_spacing = total_distance / (num_stations * 2)  # Minimum distance between stations
        
        last_distance = -min_spacing  # Initialize with negative spacing to ensure first station is included
        for station in selected_stations:
            if station['distance_from_start'] - last_distance >= min_spacing:
                final_stations.append(station)
                last_distance = station['distance_from_start']
        
        return final_stations

    def calculate_station_density(self):
        """Calculate the density of stations in the surrounding area"""
        densities = []
        for idx, row in self.df.iterrows():
            nearby_stations = self.df[
                ((self.df['latitude'] - row['latitude']).abs() < 0.5) & 
                ((self.df['longitude'] - row['longitude']).abs() < 0.5)
            ].shape[0]
            densities.append(nearby_stations)
        return np.array(densities)

    def calculate_distance_from_cities(self):
        """Calculate distance from major cities"""
        # Major Indian cities coordinates (example)
        major_cities = {
            'Mumbai': (19.0760, 72.8777),
            'Delhi': (28.6139, 77.2090),
            'Bangalore': (12.9716, 77.5946),
            'Chennai': (13.0827, 80.2707)
        }
        
        distances = []
        for idx, row in self.df.iterrows():
            station_coords = (row['latitude'], row['longitude'])
            min_distance = min(
                geodesic(station_coords, city_coords).kilometers 
                for city_coords in major_cities.values()
            )
            distances.append(min_distance)
        return np.array(distances)

    def calculate_deviation(self, point, src_coords, dest_coords):
        """Calculate deviation of a point from the route"""
        route_line = geodesic(src_coords, dest_coords).kilometers
        dist_src = geodesic(src_coords, point).kilometers
        dist_dest = geodesic(point, dest_coords).kilometers
        
        s = (route_line + dist_src + dist_dest) / 2
        try:
            area = (s*(s-route_line)*(s-dist_src)*(s-dist_dest)) ** 0.5
            return (2 * area) / route_line
        except:
            return float('inf')

    def setup_gui(self):
        """Setup the GUI"""
        # GUI Setup
        self.root = tk.Tk()
        self.root.title("EV Charging Station Finder")
        self.root.geometry("1200x1000")  # Increased width and height
        
        # Configure style
        style = ttk.Style()
        style.configure('Custom.TButton', padding=10)
        style.configure('Custom.TLabel', padding=5)
        style.configure('Title.TLabel', font=('Helvetica', 16, 'bold'))
        
        # Main container with padding
        main_container = ttk.Frame(self.root, padding="10")
        main_container.pack(fill='both', expand=True)

        # Title
        title_label = ttk.Label(
            main_container, 
            text="EV Charging Station Finder", 
            style='Title.TLabel'
        )
        title_label.pack(pady=(0, 20))

        # Input Fields in a better organized frame
        self.frame = ttk.LabelFrame(main_container, text="Route Information", padding="5")
        self.frame.pack(fill='x', padx=10, pady=5)

        # More compact input layout
        input_frame = ttk.Frame(self.frame)
        input_frame.pack(fill='x', padx=5, pady=2)
        
        # Source input
        ttk.Label(input_frame, text="Source:", style='Custom.TLabel').pack(side='left', padx=5)
        self.entry_source = ttk.Entry(input_frame, width=25)
        self.entry_source.pack(side='left', padx=5)
        
        # Destination input
        ttk.Label(input_frame, text="Destination:", style='Custom.TLabel').pack(side='left', padx=5)
        self.entry_destination = ttk.Entry(input_frame, width=25)
        self.entry_destination.pack(side='left', padx=5)
        
        # Search button
        self.btn_find = ttk.Button(
            input_frame, 
            text="Find Stations", 
            command=self.find_stations,
            style='Custom.TButton'
        )
        self.btn_find.pack(side='left', padx=10)

        # Example button in the same line
        ttk.Button(
            input_frame, 
            text="Try: Mumbai to Delhi", 
            command=lambda: (
                self.entry_source.delete(0, tk.END),
                self.entry_source.insert(0, "Mumbai"),
                self.entry_destination.delete(0, tk.END),
                self.entry_destination.insert(0, "Delhi")
            ),
            style='Custom.TButton'
        ).pack(side='left', padx=5)

        # Load and resize EV icon
        try:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            icon_path = os.path.join(script_dir, "ev_icon1.png")
            
            print(f"Attempting to load icon from: {icon_path}")
            
            original_icon = Image.open(icon_path)
            resized_icon = original_icon.resize((40, 40), Image.Resampling.LANCZOS)
            self.ev_icon = ImageTk.PhotoImage(resized_icon)
            print("Icon loaded successfully")
        except Exception as e:
            print(f"Error loading icon: {e}")
            self.ev_icon = None

        # Map Display with border and shadow effect
        map_frame = ttk.LabelFrame(main_container, text="Route Map", padding="10")
        map_frame.pack(fill='x', padx=10, pady=5)
        
        self.map_widget = TkinterMapView(map_frame, width=1150, height=400, corner_radius=10)
        self.map_widget.pack(pady=5)
        
        # Center on India and set appropriate zoom
        self.map_widget.set_position(23.5937, 78.9629)  # Center position for India
        self.map_widget.set_zoom(5)  # Adjusted zoom level for India
        
        # Set tile server
        self.map_widget.set_tile_server(
            "https://mt0.google.com/vt/lyrs=m&hl=en&x={x}&y={y}&z={z}&s=Ga",
            max_zoom=22
        )

        # Recommendations table
        self.recommendations_frame = ttk.LabelFrame(
            main_container, 
            text="Recommended Charging Stops", 
            padding="10"
        )
        self.recommendations_frame.pack(fill='both', expand=True, padx=10, pady=5)

        # Configure tree style
        style.configure(
            "Custom.Treeview",
            background="#ffffff",
            fieldbackground="#ffffff",
            rowheight=30,
            font=('Helvetica', 10)
        )
        
        # Create treeview
        self.tree_recommended = ttk.Treeview(
            self.recommendations_frame,
            columns=('Station', 'Distance', 'Deviation', 'Latitude', 'Longitude'),
            show='headings',
            height=10,
            style="Custom.Treeview"
        )

        # Configure headings
        self.tree_recommended.heading('Station', text='Charging Station')
        self.tree_recommended.heading('Distance', text='Distance from Start')
        self.tree_recommended.heading('Deviation', text='Deviation from Route')
        self.tree_recommended.heading('Latitude', text='Latitude')
        self.tree_recommended.heading('Longitude', text='Longitude')

        # Configure columns
        self.tree_recommended.column('Station', width=300, anchor='w')
        self.tree_recommended.column('Distance', width=150, anchor='center')
        self.tree_recommended.column('Deviation', width=150, anchor='center')
        self.tree_recommended.column('Latitude', width=100, anchor='center')
        self.tree_recommended.column('Longitude', width=100, anchor='center')

        # Add scrollbar
        scrollbar = ttk.Scrollbar(
            self.recommendations_frame,
            orient='vertical',
            command=self.tree_recommended.yview
        )
        self.tree_recommended.configure(yscrollcommand=scrollbar.set)

        # Pack the table and scrollbar
        self.tree_recommended.pack(side='left', fill='both', expand=True)
        scrollbar.pack(side='right', fill='y')

        # Configure row colors
        self.tree_recommended.tag_configure('oddrow', background='#F5F5F5')
        self.tree_recommended.tag_configure('evenrow', background='#FFFFFF')

        # Bind click event
        self.tree_recommended.bind('<<TreeviewSelect>>', 
            lambda e: self.on_station_select(e, self.tree_recommended))

    def find_stations(self):
        """Find and display recommended charging stations"""
        source = self.entry_source.get()
        destination = self.entry_destination.get()
        
        if not source or not destination:
            messagebox.showerror("Input Error", "Please enter both source and destination.")
            return
        
        src_coords = self.get_coordinates(source)
        dest_coords = self.get_coordinates(destination)
        
        if not src_coords or not dest_coords:
            messagebox.showerror("Error", "Could not find locations. Try again!")
            return

        # Clear previous markers and paths
        self.map_widget.delete_all_marker()
        self.map_widget.delete_all_path()

        # Draw the direct route line first (source to destination)
        self.map_widget.set_path(
            [src_coords, dest_coords],
            color="green",
            width=3
        )

        # Add source marker
        self.map_widget.set_marker(
            src_coords[0], 
            src_coords[1], 
            text="Source",
            marker_color_circle="white",
            marker_color_outside="green",
            text_color="black"
        )

        # Clear previous table entries
        for item in self.tree_recommended.get_children():
            self.tree_recommended.delete(item)
        
        # Find best charging stations
        total_distance = self.calculate_route_distance(src_coords, dest_coords)
        recommended_stations = self.predict_best_stations(src_coords, dest_coords, total_distance)

        # Add recommended stations to map and table
        for idx, station in enumerate(recommended_stations, 1):
            station_coords = (station['latitude'], station['longitude'])
            
            # Add marker with EV icon
            self.map_widget.set_marker(
                station['latitude'], 
                station['longitude'], 
                text=f"Stop {idx}: {station['name']}", 
                icon=self.ev_icon,
                marker_color_circle="white",
                marker_color_outside="gray",
                text_color="black"
            )
            
            # Add to table with proper formatting
            self.tree_recommended.insert('', 'end', values=(
                f"Stop {idx}: {station['name']}", 
                f"{station['distance_from_start']:.1f} km",
                f"{station['route_deviation']:.1f} km",
                f"{station['latitude']:.4f}",
                f"{station['longitude']:.4f}"
            ), tags=('evenrow' if idx % 2 == 0 else 'oddrow'))

        # Add destination marker
        self.map_widget.set_marker(
            dest_coords[0], 
            dest_coords[1], 
            text="Destination",
            marker_color_circle="white",
            marker_color_outside="red",
            text_color="black"
        )

        # Calculate center point and appropriate zoom level to show the route
        center_lat = (src_coords[0] + dest_coords[0]) / 2
        center_lon = (src_coords[1] + dest_coords[1]) / 2
        
        # Calculate appropriate zoom level based on distance
        lat_diff = abs(src_coords[0] - dest_coords[0])
        lon_diff = abs(src_coords[1] - dest_coords[1])
        max_diff = max(lat_diff, lon_diff)
        
        # Rough approximation for zoom level
        zoom_level = min(12, max(5, int(7 - math.log2(max_diff))))
        
        # Set map position and zoom
        self.map_widget.set_position(center_lat, center_lon)
        self.map_widget.set_zoom(zoom_level)

        # Show route information
        route_info = (
            f"Total route distance: {total_distance:.1f} km\n"
            f"Recommended charging stops: {len(recommended_stations)}\n"
            f"Average distance between stops: {total_distance/max(len(recommended_stations), 1):.1f} km"
        )
        messagebox.showinfo("Route Information", route_info)

    def get_coordinates(self, address):
        """Get coordinates with error handling and retries"""
        try:
            # Add India to make search more accurate
            search_address = f"{address}, India"
            geolocator = Nominatim(
                user_agent="ev_station_finder_" + str(hash(search_address))[:8],
                timeout=10
            )
            location = geolocator.geocode(search_address)
            
            if location and self.is_within_india(location.latitude, location.longitude):
                return (location.latitude, location.longitude)
            else:
                messagebox.showerror("Location Error", 
                    "Location not found within India. Please enter a valid Indian location.")
                return None
        except Exception as e:
            print(f"Geocoding error: {e}")
            messagebox.showerror("Error", 
                "Unable to find location. Please check your internet connection and try again.")
            return None

    def is_within_india(self, lat, lon):
        """Check if coordinates are within India's boundaries"""
        return (6.4626999 <= lat <= 35.513327 and 
                68.162386 <= lon <= 97.395561)

    def calculate_route_distance(self, src_coords, dest_coords):
        """Calculate total route distance in kilometers"""
        return geodesic(src_coords, dest_coords).kilometers

    def on_station_select(self, event, tree_widget):
        """Handle station selection in either table"""
        if not tree_widget.selection():
            return
            
        try:
            selected_item = tree_widget.selection()[0]
            values = tree_widget.item(selected_item)['values']
            
            # Verify we have valid values
            if not values or len(values) < 5:
                return
                
            try:
                lat = float(values[3])
                lon = float(values[4])
            except (ValueError, TypeError):
                messagebox.showerror("Error", "Invalid coordinates in selected station")
                return
                
            # Center map on selected station with adjusted zoom
            self.map_widget.set_position(lat, lon)
            self.map_widget.set_zoom(10)  # Slightly reduced zoom level
            
            # Ensure we don't zoom out too far from India
            if self.map_widget.zoom < 5:
                self.map_widget.set_zoom(5)
                
        except Exception as e:
            print(f"Error selecting station: {str(e)}")
            messagebox.showerror("Error", "Could not select station. Please try again.")

if __name__ == "__main__":
    app = EVStationRecommender()
    app.root.mainloop()