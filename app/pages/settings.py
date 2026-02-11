#/app/pages/settings.py
import streamlit as st
import os
from dotenv import load_dotenv, set_key
import datetime
import logging
import subprocess
from pathlib import Path
import shutil


# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)



# Load existing environment variables
load_dotenv()

st.sidebar.markdown("# Settings")

def save_api_key(key_name, value):
    env_path = os.path.join(os.path.dirname(__file__), '..', '..', '.env')
    set_key(env_path, key_name, value)
    os.environ[key_name] = value

def read_feedback():
    feedback_file = os.path.join(os.path.dirname(__file__), '..', '..', 'feedback', 'user_feedback.txt')
    if os.path.exists(feedback_file):
        with open(feedback_file, 'r') as f:
            return f.read()
    return "No feedback submitted yet."

def apply_tracing_setting(enable_tracing):
    if enable_tracing:
        # Enable tracing
        warnings.filterwarnings("default", message="Overriding of current TracerProvider is not allowed")
    else:
        # Disable tracing
        warnings.filterwarnings("ignore", message="Overriding of current TracerProvider is not allowed")


def reset_memories(long=False, short=False, entities=False, kickoff_outputs=False, all_memories=False):
    """
    Reset specified types of CrewAI memory using the crewAI CLI commands.
    """
    try:
        logger.info(f"Starting memory reset - Settings: long={long}, short={short}, "
                   f"entities={entities}, kickoff_outputs={kickoff_outputs}, all={all_memories}")
        
        messages = []

        # If all_memories is True, use the -a flag
        if all_memories:
            logger.info("Resetting all memories")
            result = subprocess.run(
                ['crewai', 'reset-memories', '-a'], 
                capture_output=True, 
                text=True,
                check=True
            )
            messages.append("All memories have been reset.")
            return True, "\n".join(messages)

        # Reset individual memory types
        if long:
            logger.info("Resetting long-term memory")
            subprocess.run(['crewai', 'reset-memories', '-l'], check=True)
            messages.append("Long-term memory reset.")
        
        if short:
            logger.info("Resetting short-term memory")
            subprocess.run(['crewai', 'reset-memories', '-s'], check=True)
            messages.append("Short-term memory reset.")
            
        if entities:
            logger.info("Resetting entity memory")
            subprocess.run(['crewai', 'reset-memories', '-e'], check=True)
            messages.append("Entity memory reset.")
            
        if kickoff_outputs:
            logger.info("Resetting kickoff outputs")
            subprocess.run(['crewai', 'reset-memories', '-k'], check=True)
            messages.append("Latest kickoff outputs reset.")

        if messages:
            logger.info(f"Memory reset successful: {messages}")
            return True, "\n".join(messages)
        else:
            logger.warning("No memory types selected for reset")
            return False, "Please select at least one memory type to reset."

    except subprocess.CalledProcessError as e:
        error_msg = f"Error executing crewAI command: {e.stderr}"
        logger.error(error_msg)
        return False, error_msg
    except Exception as e:
        error_msg = f"Error resetting memories: {str(e)}"
        logger.error(error_msg, exc_info=True)
        return False, error_msg

def save_feedback(user_email, feedback):
    try:
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        feedback_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'feedback')
        feedback_file = os.path.join(feedback_dir, 'user_feedback.txt')
        
        logger.info(f"Attempting to save feedback to: {feedback_file}")
        
        with open(feedback_file, 'a') as f:
            f.write(f"Timestamp: {timestamp}\n")
            f.write(f"User Email: {user_email}\n")
            f.write(f"Feedback: {feedback}\n")
            f.write("-" * 50 + "\n")
        
        logger.info("Feedback successfully saved.")
        return True
    except Exception as e:
        logger.error(f"Error saving feedback: {str(e)}")
        return False

def show():
    st.title("Settings")
    
    st.write("Configure your research assistant settings and API keys here.")
    
    # API Key Settings
    st.header("API Keys")
    
    # Use the actual variable names from .env
    api_keys = {
        "OPENAI_API_KEY": "OpenAI",
        "SERPER_API_KEY": "Serper",
        "GOOGLE_API_KEY": "Google",
        "ANTHROPIC_API_KEY": "Anthropic"
    }
    
    selected_api = st.selectbox("Select API to configure", list(api_keys.keys()) + ["Add Custom API"])
    
    if selected_api == "Add Custom API":
        custom_api_name = st.text_input("Enter custom API key name (e.g., NEW_SERVICE_API_KEY)")
        custom_api_key = st.text_input(f"Enter value for {custom_api_name}", type="password")
        if st.button(f"Save {custom_api_name}"):
            if custom_api_name:
                save_api_key(custom_api_name, custom_api_key)
                st.success(f"{custom_api_name} saved successfully!")
                # Add the new API to the list for future selection
                api_keys[custom_api_name] = custom_api_name.replace("_API_KEY", "").capitalize()
            else:
                st.error("Please enter a name for the custom API key")
    else:
        api_key = st.text_input(f"Enter value for {selected_api}", value=os.getenv(selected_api, ""), type="password")
        if st.button(f"Save {selected_api}"):
            save_api_key(selected_api, api_key)
            st.success(f"{selected_api} saved successfully!")

    # Display current API keys
    st.subheader("Current API Keys")
    for env_var, api_name in api_keys.items():
        key_value = os.getenv(env_var, "")
        st.text(f"{env_var}: {'*' * len(key_value) if key_value else 'Not set'}")

    # Other Settings
    st.header("General Settings")

    # Tool Settings
    st.header("Tool Settings")
    
    st.multiselect("Enabled Tools", ["Web Search", "Data Analysis", "PDF Reader", "Code Interpreter"])

    # Feedback
    if st.checkbox("View Submitted Feedback"):
        feedback_content = read_feedback()
        st.text_area("Feedback Log", feedback_content, height=300)
        if st.button("Refresh Feedback"):
            st.experimental_rerun()


    # Memory management.  
    st.header("Memory Management")
    st.write("Select the types of memory you want to reset:")

    col1, col2 = st.columns(2)
    with col1:
        reset_long = st.checkbox("Long-term Memory")
        reset_short = st.checkbox("Short-term Memory")
        reset_entities = st.checkbox("Entity Memory")
    with col2:
        reset_kickoff = st.checkbox("Latest Kickoff Outputs")
        reset_all = st.checkbox("Reset All Memories")


    if st.button("Reset Selected Memories"):
        with st.spinner("Resetting selected memories..."):
            success, message = reset_memories(
                long=reset_long,
                short=reset_short,
                entities=reset_entities,
                kickoff_outputs=reset_kickoff,
                all_memories=reset_all
            )
            if success:
                st.success("✅ Memories reset successfully!")
                st.info(message)
                
                # Show a warning if no specific types were selected
                if not any([reset_long, reset_short, reset_entities, reset_kickoff, reset_all]):
                    st.warning("No specific memory types were selected. Please select at least one type to reset.")
            else:
                st.error(f"❌ Failed to reset memories: {message}")

    with st.expander("ℹ️ About Memory Management"):
        st.markdown("""
        **Types of Memory:**
        - **Long-term Memory**: Persistent storage of important information across multiple sessions
        - **Short-term Memory**: Temporary storage for the current session
        - **Entity Memory**: Storage of information about specific entities (people, places, concepts)
        - **Kickoff Outputs**: Results from the most recent crew execution
        
        Resetting memories can help if you're experiencing unexpected behavior or want to start fresh.
        Note: This uses the official crewAI CLI commands to reset memories.
        """)

    # Advanced Settings
    st.header("Advanced Settings")
    
    # Tracing Toggle
    enable_tracing = st.checkbox("Enable Tracing", value=st.session_state.get('enable_tracing', False), key="settings_enable_tracing")
    if enable_tracing != st.session_state.get('enable_tracing', False):
        st.session_state.enable_tracing = enable_tracing
        apply_tracing_setting(enable_tracing)
        if enable_tracing:
            st.success("Tracing enabled. This may affect performance but provides detailed execution information.")
        else:
            st.success("Tracing disabled. This may improve performance.")
    
    # Debug Mode Toggle
    debug_mode = st.checkbox("Enable Debug Mode", value=st.session_state.get('debug_mode', False), key="settings_debug_mode")
    if debug_mode != st.session_state.get('debug_mode', False):
        st.session_state.debug_mode = debug_mode
        st.success("Debug mode setting updated. Please refresh the page for changes to take effect.")
    
    # Dev Mode Toggle
    dev_mode = st.checkbox("Enable Dev Mode", value=st.session_state.get('dev_mode', False), key="settings_dev_mode")
    if dev_mode != st.session_state.get('dev_mode', False):
        st.session_state.dev_mode = dev_mode
        st.success("Dev mode setting updated. Please refresh the page for changes to take effect.")

    # Realtime Voice Toggle (only visible in Dev mode)
    if st.session_state.get('dev_mode', False):
        enable_realtime_voice = st.checkbox("Enable Realtime Voice Interaction", value=st.session_state.get('enable_realtime_voice', False), key="settings_enable_realtime_voice")
        if enable_realtime_voice != st.session_state.get('enable_realtime_voice', False):
            st.session_state.enable_realtime_voice = enable_realtime_voice
            st.success("Realtime Voice Interaction setting updated. Please refresh the page for changes to take effect.")

    # Save all settings
    if st.button("Save All Settings"):
        # Here you would save all the settings to a configuration file or database
        st.success("All settings saved successfully!")

    st.sidebar.header("Feedback & Suggestions")
    user_email = st.sidebar.text_input("Your Email")
    feedback = st.sidebar.text_area("Your Feedback")

    if st.sidebar.button("Submit Feedback"):
        if user_email and feedback:
            if save_feedback(user_email, feedback):
                st.sidebar.success("Thank you for your feedback!")
                logger.info("Feedback submission successful")
            else:
                st.sidebar.error("An error occurred while saving your feedback. Please try again.")
                logger.error("Feedback submission failed")
        else:
            st.sidebar.warning("Please provide both email and feedback.")
            logger.warning("Attempted feedback submission with missing email or feedback")

    # Debug Mode Toggle
    st.sidebar.markdown("Debug Settings:")
    debug_mode = st.sidebar.checkbox("Enable Debug Mode", value=st.session_state.get('debug_mode', False))
    if debug_mode != st.session_state.get('debug_mode', False):
        st.session_state.debug_mode = debug_mode
        st.success("Debug mode setting updated. Please refresh the page for changes to take effect.")
    
    # Dev Mode Toggle
    st.sidebar.markdown("Dev mode Settings:")
    dev_mode = st.sidebar.checkbox("Enable Dev Mode", value=st.session_state.get('dev_mode', False))
    if debug_mode != st.session_state.get('dev_mode', False):
        st.session_state.dev_mode = dev_mode
        st.success("Dev mode setting updated. Please refresh the page for changes to take effect.")


if __name__ == "__main__":
    show()
    # Footer
    st.markdown("---")
    st.text("© 2024 CSIRO Research Assistant.    Under construction! ") 
