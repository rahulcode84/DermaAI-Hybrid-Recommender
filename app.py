import streamlit as st
import pandas as pd
import pickle
import json
import os
import boto3

# --- Configuration ---
bucket_name = 'dram-unique-123456'
local_path = 'Hybrid-Recommendation-System'
s3_prefix = 'ml-models/Hybrid-Recommendation-System/metadata/'

# AWS S3 setup
@st.cache_resource
def get_s3_client():
    """Initialize S3 client with caching"""
    region = boto3.Session().region_name
    return boto3.client('s3', region_name=region)

def download_dir(local_path, s3_prefix):
    """Download directory from S3"""
    s3 = get_s3_client()
    os.makedirs(local_path, exist_ok=True)
    paginator = s3.get_paginator('list_objects_v2')
    for result in paginator.paginate(Bucket=bucket_name, Prefix=s3_prefix):
        if 'Contents' in result:
            for key in result['Contents']:
                s3_key = key['Key']
                local_file = os.path.join(local_path, os.path.relpath(s3_key, s3_prefix))
                s3.download_file(bucket_name, s3_key, local_file)

# --- Load Models and Data ---
@st.cache_data(ttl=3600)  # Cache for 1 hour
def load_recommendation_model():
    """Load the hybrid similarity matrix"""
    try:
        model_path = "Hybrid-Recommendation-System/hybrid_similarity.pkl"
        if not os.path.exists(model_path):
            return None, f"Model file not found at: {model_path}"
        
        with open(model_path, "rb") as file:
            hybrid_sim = pickle.load(file)
        return hybrid_sim, None
    except Exception as e:
        return None, f"Error loading model: {str(e)}"

@st.cache_data(ttl=1800)  # Cache for 30 minutes
def load_data():
    """Load product metadata with enhanced error handling"""
    try:
        csv_path = "Hybrid-Recommendation-System/products.csv"
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"CSV file not found at: {csv_path}")
        
        df = pd.read_csv(csv_path)
        
        # Basic data validation
        required_columns = ['product_id', 'product_name', 'primary_category', 'brand_name', 'price_usd']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        
        # Clean data
        df = df.dropna(subset=['product_id', 'product_name', 'primary_category'])
        
        return df, None
        
    except FileNotFoundError as e:
        return None, f"Data file not found: {e}"
    except pd.errors.EmptyDataError:
        return None, "The CSV file is empty."
    except pd.errors.ParserError as e:
        return None, f"Error parsing CSV file: {e}"
    except ValueError as e:
        return None, f"Data validation error: {e}"
    except Exception as e:
        return None, f"Unexpected error loading data: {e}"

# --- Recommendation Logic ---
def recommend_products(product_id, hybrid_sim, products_df, num_recommendations=5):
    """
    Generate product recommendations using the hybrid similarity matrix
    
    Args:
        product_id (str): ID of the product to get recommendations for
        hybrid_sim: Loaded similarity matrix
        products_df: Product metadata DataFrame
        num_recommendations (int): Number of recommendations to return
    
    Returns:
        list: List of recommended products with details
    """
    try:
        product_id = str(product_id)  # Ensure product ID is a string

        # Check if product exists in the similarity matrix
        if product_id not in hybrid_sim.index:
            return [], f"Product ID '{product_id}' not found in similarity matrix"

        # Get similarity scores
        scores = hybrid_sim.loc[product_id].sort_values(ascending=False)

        # Exclude the input product itself
        recommended_products = scores.iloc[1:num_recommendations+1].index.astype(str)

        # Retrieve product details
        recommendations = products_df[
            products_df["product_id"].isin(recommended_products)
        ][["product_name", "brand_name", "primary_category", "price_usd"]].to_dict(orient="records")
        
        return recommendations, None
        
    except Exception as e:
        return [], f"Error generating recommendations: {str(e)}"

# --- Page Configuration ---
st.set_page_config(
    page_title="DermaAI",
    page_icon="🧴",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --- Custom CSS for Styling ---
def local_css():
    st.markdown("""
        <style>
            /* --- Base & Background --- */
            @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');

            html, body, [class*="css"] {
                font-family: 'Poppins', sans-serif;
            }

            /* --- Hide Streamlit Header/Footer --- */
            .stApp > header,
            .stApp > footer {
                visibility: hidden;
            }
            
            /* --- Main App Container --- */
            .main > div {
                background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
                padding: 2rem;
                min-height: 100vh;
            }

            /* --- Glassmorphism Card --- */
            .glass-card {
                background: rgba(255, 255, 255, 0.25);
                box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.37);
                backdrop-filter: blur(10px);
                -webkit-backdrop-filter: blur(10px);
                border-radius: 20px;
                border: 1px solid rgba(255, 255, 255, 0.18);
                padding: 2.5rem 3rem;
                max-width: 800px;
                margin: 2rem auto;
                transition: all 0.3s ease;
            }

            .glass-card:hover {
                box-shadow: 0 12px 40px 0 rgba(31, 38, 135, 0.45);
            }

            /* --- Title & Header --- */
            @keyframes glow {
                0% { text-shadow: 0 0 5px #fff, 0 0 10px #fff, 0 0 15px #007bff, 0 0 20px #007bff; }
                50% { text-shadow: 0 0 10px #fff, 0 0 20px #fff, 0 0 30px #007bff, 0 0 40px #007bff; }
                100% { text-shadow: 0 0 5px #fff, 0 0 10px #fff, 0 0 15px #007bff, 0 0 20px #007bff; }
            }

            .title-container {
                text-align: center;
                margin-bottom: 2rem;
                animation: fadeIn 1s ease-in-out;
            }

            .title {
                font-size: 3.5rem;
                font-weight: 700;
                color: #2c3e50;
                animation: glow 3s ease-in-out infinite alternate;
                margin-bottom: 0.5rem;
            }

            .tagline {
                font-size: 1.2rem;
                color: #576574;
                margin-top: 0;
            }
            
            /* --- Widget Styling --- */
            .stSelectbox > div > div > div {
                border-radius: 15px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.05);
                transition: all 0.3s ease;
                border: 1px solid transparent;
            }

            .stSelectbox > div > div > div:hover {
                box-shadow: 0 4px 12px rgba(0, 123, 255, 0.3);
                border: 1px solid rgba(0, 123, 255, 0.5);
            }

            .stSlider > div > div > div {
                border-radius: 15px;
            }
            
            /* --- Button Styling --- */
            .stButton > button {
                width: 100%;
                border-radius: 15px;
                padding: 1rem;
                font-size: 1.1rem;
                font-weight: 600;
                color: white;
                background: linear-gradient(45deg, #007bff, #0056b3);
                border: none;
                box-shadow: 0 4px 15px rgba(0, 123, 255, 0.4);
                transition: all 0.3s ease;
            }

            .stButton > button:hover {
                background: linear-gradient(45deg, #0056b3, #007bff);
                box-shadow: 0 6px 20px rgba(0, 123, 255, 0.6);
                transform: translateY(-2px);
            }

            .stButton > button:active {
                transform: translateY(0px);
            }
            
            /* --- Recommendation Cards --- */
            .recommendation-header {
                text-align: center;
                font-size: 2rem;
                font-weight: 600;
                color: #2c3e50;
                margin-top: 3rem;
                margin-bottom: 1.5rem;
                animation: fadeIn 1s ease;
            }

            .rec-card {
                background: rgba(255, 255, 255, 0.6);
                border-radius: 15px;
                padding: 1.5rem;
                box-shadow: 0 4px 15px rgba(0,0,0,0.1);
                transition: all 0.3s ease;
                border: 1px solid rgba(255, 255, 255, 0.3);
                margin-bottom: 1rem;
            }

            .rec-card:hover {
                transform: translateY(-5px) scale(1.02);
                box-shadow: 0 8px 25px rgba(0,0,0,0.15);
            }

            .rec-card h3 {
                font-size: 1.2rem;
                font-weight: 600;
                color: #0056b3;
                margin-bottom: 0.5rem;
                margin-top: 0;
            }

            .rec-card p {
                font-size: 0.95rem;
                color: #576574;
                margin: 0.2rem 0;
            }

            .rec-card strong {
                color: #2c3e50;
            }

            /* --- Animations --- */
            @keyframes fadeIn {
                from { opacity: 0; }
                to { opacity: 1; }
            }

            @keyframes slideInUp {
                from { opacity: 0; transform: translateY(30px); }
                to { opacity: 1; transform: translateY(0); }
            }

            /* --- Responsive Design --- */
            @media (max-width: 768px) {
                .title {
                    font-size: 2.5rem;
                }
                
                .glass-card {
                    padding: 1.5rem 2rem;
                    margin: 1rem;
                }
            }

        </style>
    """, unsafe_allow_html=True)

# --- Main Application ---
def main():
    # Apply custom CSS
    local_css()

    # Header
    st.markdown("""
        <div class="title-container">
            <h1 class="title">🧴 DermaAI Skincare Recommender</h1>
            <p class="tagline">Healthy Skin, Smart Care ✨</p>
        </div>
    """, unsafe_allow_html=True)

    # Model download section
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("### 📥 Setup")
    
    # Check if files already exist
    model_exists = os.path.exists("metadata/hybrid_similarity.pkl")
    data_exists = os.path.exists("metadata/products.csv")
    
    if model_exists and data_exists:
        st.success("✅ Model and data files are already available!")
        show_download = st.checkbox("🔄 Re-download files", help="Check this to download fresh files from S3")
    else:
        st.warning("⚠️ Model files not found. Please download them from S3.")
        show_download = True
    
    if show_download:
        col1, col2 = st.columns([3, 1])
        with col1:
            st.info("Click below to download the recommendation model from S3")
        with col2:
            download_button = st.button("📥 Download Model", type="secondary")
        
        if download_button:
            with st.spinner('Downloading Model...'):
                try:
                    # Debug: Check S3 connection and list files
                    s3 = get_s3_client()
                    st.write("🔍 Checking S3 connection...")
                    
                    # List objects to see what's available
                    response = s3.list_objects_v2(Bucket=bucket_name, Prefix=s3_prefix, MaxKeys=10)
                    if 'Contents' in response:
                        st.write(f"📁 Found {len(response['Contents'])} files in S3:")
                        for obj in response['Contents'][:5]:  # Show first 5 files
                            st.write(f"   • {obj['Key']}")
                    else:
                        st.error(f"❌ No files found in S3 bucket '{bucket_name}' with prefix '{s3_prefix}'")
                        st.stop()
                    
                    # Download files
                    downloaded_files = download_dir(local_path, s3_prefix)
                    st.success('✅ Model Downloaded Successfully!')
                    
                    # Clear cache to reload new data
                    st.cache_data.clear()
                    st.rerun()
                    
                except Exception as e:
                    st.error(f"❌ Error downloading model: {str(e)}")
                    st.write("💡 **Troubleshooting tips:**")
                    st.write("1. Check if your AWS credentials are properly configured")
                    st.write("2. Verify the S3 bucket name and prefix are correct")
                    st.write("3. Ensure you have read permissions for the S3 bucket")
                    st.write(f"4. Current bucket: `{bucket_name}`, prefix: `{s3_prefix}`")
    
    st.markdown('</div>', unsafe_allow_html=True)

    # Load data and model
    products_df, data_error = load_data()
    hybrid_sim, model_error = load_recommendation_model()
    
    # Check for errors
    if data_error:
        st.error(f"❌ {data_error}")
        st.info("📥 Please download the model first using the button above.")
        st.stop()
    
    if model_error:
        st.error(f"❌ {model_error}")
        st.info("📥 Please download the model first using the button above.")
        st.stop()

    # Main interface
    with st.container():
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)

        # Category selection
        categories = sorted(products_df["primary_category"].dropna().unique())
        if not categories:
            st.error("❌ No categories found in the data.")
            st.stop()
            
        selected_category = st.selectbox(
            "🏷️ Select a category:", 
            categories,
            help="Choose the product category you're interested in"
        )

        # Filter products based on selected category
        filtered_products = products_df[products_df["primary_category"] == selected_category]
        
        if filtered_products.empty:
            st.warning(f"⚠️ No products found in category: {selected_category}")
            st.stop()

        # Product selection
        product_names = sorted(filtered_products["product_name"].unique())
        product_name = st.selectbox(
            "🧴 Choose a product:", 
            product_names,
            help="Select the specific product you want recommendations for"
        )

        # Get product ID
        try:
            product_id = filtered_products.loc[
                filtered_products["product_name"] == product_name, 
                "product_id"
            ].iloc[0]
        except IndexError:
            st.error("❌ Could not find product ID for selected product.")
            st.stop()

        # Number of recommendations
        num_recommendations = st.slider(
            "🔢 Number of Recommendations:", 
            min_value=1, 
            max_value=10, 
            value=5,
            help="How many similar products would you like to see?"
        )

        # Get recommendations button
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            get_recs_button = st.button(
                "✨ Get Recommendations", 
                type="primary",
                use_container_width=True
            )

        st.markdown('</div>', unsafe_allow_html=True)

    # Handle recommendation request
    if get_recs_button:
        with st.spinner('🔍 Finding the perfect products for you...'):
            recommendations, error = recommend_products(
                product_id, hybrid_sim, products_df, num_recommendations
            )
            
            if error:
                st.error(f"❌ {error}")
                st.session_state.recommendations = None
            elif recommendations:
                st.session_state.recommendations = recommendations
                st.success(f"✅ Found {len(recommendations)} recommendations!")
            else:
                st.warning("⚠️ No recommendations found for this product.")
                st.session_state.recommendations = None

    # Display recommendations
    if st.session_state.get('recommendations'):
        recommendations = st.session_state.recommendations
        
        st.markdown('<h2 class="recommendation-header">Your Personalized Recommendations</h2>', unsafe_allow_html=True)
        
        # Display recommendations using Streamlit columns
        num_cols = min(3, len(recommendations))  # Maximum 3 columns
        
        for i in range(0, len(recommendations), num_cols):
            cols = st.columns(num_cols)
            
            for j, col in enumerate(cols):
                if i + j < len(recommendations):
                    rec = recommendations[i + j]
                    
                    # Handle missing values gracefully
                    name = rec.get('product_name', 'Unknown Product')
                    brand = rec.get('brand_name', 'Unknown Brand')
                    category = rec.get('primary_category', 'Unknown Category')
                    price = rec.get('price_usd', 'N/A')
                    
                    # Format price
                    if price != 'N/A' and price is not None:
                        try:
                            price = f"${float(price):.2f}"
                        except (ValueError, TypeError):
                            price = f"${price}"
                    
                    with col:
                        # Create a styled container for each recommendation
                        st.markdown(f"""
                            <div class="rec-card">
                                <h3>#{i+j+1} {name}</h3>
                                <p><strong>Brand:</strong> {brand}</p>
                                <p><strong>Category:</strong> {category}</p>
                                <p><strong>Price:</strong> {price}</p>
                            </div>
                        """, unsafe_allow_html=True)
        
        # Add a clear button
        col1, col2, col3 = st.columns([1, 1, 1])
        with col2:
            if st.button("🗑️ Clear Recommendations"):
                st.session_state.recommendations = None
                st.rerun()

    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #576574;'>"
        "Built with ❤️ using Streamlit | Sephora Skincare Recommender"
        "</div>", 
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()