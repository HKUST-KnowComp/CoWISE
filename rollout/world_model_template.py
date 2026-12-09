"""Default program shown to the code-data rewriting model."""


def parse_observation(observation):
    # Extract structured information from an observation.
    # Called by the program when needed, not separately by the executor.
    return {}


def init_belief():
    # Create and return the belief when initialization is implemented.
    # None means initialization is not yet available.
    return None


def correct_belief(belief, observation):
    # Update belief using the current observation.
    # Call parse_observation when useful; observation may be None.
    return belief


def predict_belief(belief, action):
    # Predict the world state after the proposed action.
    # None means no code prediction is available.
    return None


def readout_observation(predicted_belief, action):
    # Express the predicted world state as feedback text for the agent.
    return ""
