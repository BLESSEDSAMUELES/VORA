import json
from config import get_config
from world_model.database import WorldModelDB
from world_model.query_engine import QueryEngine

def export_world_model():
    print("Connecting to World Model DB...")
    config = get_config()
    db = WorldModelDB(config)
    db.initialize()
    
    engine = QueryEngine(db, config)
    world_model = engine.get_world_model()
    
    print(f"Exporting {world_model.present_count} present objects to JSON...")
    
    # Use model_dump for Pydantic V2
    data = world_model.model_dump()
    
    output_file = "world_model.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        
    print(f"✅ Successfully exported World Model to {output_file}")

if __name__ == "__main__":
    export_world_model()
