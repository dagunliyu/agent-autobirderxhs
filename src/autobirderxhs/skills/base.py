from abc import ABC, abstractmethod
from typing import Dict, List, Type, Any, Optional
from pydantic import BaseModel, Field
from langchain_core.tools import BaseTool, Tool
from loguru import logger


class Skill(ABC):
    """
    Abstract Base Class for all Agent Skills.
    A Skill defines a specific modular function of the Agent (e.g., Image Analysis, RAG, Publishing),
    with explicit Type-safe Pydantic input/output schemas, and can easily be loaded as standard LangChain Tools.
    """
    name: str = Field(..., description="Unique machine-readable name of the skill")
    description: str = Field(..., description="Detailed description explaining what the skill does and when the agent should use it")
    input_schema: Type[BaseModel] = Field(..., description="Pydantic model schema representing required inputs")
    output_schema: Type[BaseModel] = Field(..., description="Pydantic model schema representing outputs")

    @abstractmethod
    def execute(self, params: Any) -> Any:
        """
        Executes the skill's logic synchronously.
        """
        pass

    async def aexecute(self, params: Any) -> Any:
        """
        Executes the skill's logic asynchronously (defaults to synchronous fallback).
        """
        return self.execute(params)

    def to_langchain_tool(self) -> BaseTool:
        """
        Converts the Skill into a standard LangChain BaseTool, 
        making it directly compatible with any standard LangChain Agent model!
        """
        class SkillTool(BaseTool):
            name: str = self.name
            description: str = self.description
            args_schema: Type[BaseModel] = self.input_schema
            
            # Use private reference to prevent Pydantic field validation conflict on parent self
            _skill: Any = None

            def __init__(self, skill_instance: 'Skill', **data):
                super().__init__(**data)
                object.__setattr__(self, "_skill", skill_instance)

            def _run(self, *args, **kwargs) -> str:
                try:
                    # Parse raw inputs into the Skill's schema
                    validated_input = self.args_schema(**kwargs)
                    result = self._skill.execute(validated_input)
                    # Support returning pydantic models cleanly
                    if isinstance(result, BaseModel):
                        return result.model_dump_json(indent=2)
                    return str(result)
                except Exception as e:
                    logger.error(f"Error executing LangChain Tool wrap for skill '{self.name}': {e}")
                    return f"Execution error: {str(e)}"

            async def _arun(self, *args, **kwargs) -> str:
                try:
                    validated_input = self.args_schema(**kwargs)
                    result = await self._skill.aexecute(validated_input)
                    if isinstance(result, BaseModel):
                        return result.model_dump_json(indent=2)
                    return str(result)
                except Exception as e:
                    logger.error(f"Error async-executing LangChain Tool wrap for skill '{self.name}': {e}")
                    return f"Execution error: {str(e)}"

        return SkillTool(skill_instance=self, description=self.description)


class SkillRegistry:
    """
    Registry for loading, discovery, and management of extensible Agent Skills.
    """

    def __init__(self):
        self._skills: Dict[str, Skill] = {}

    def register(self, skill: Skill) -> Skill:
        """
        Registers a Skill instance into the store.
        """
        if skill.name in self._skills:
            logger.warning(f"Skill '{skill.name}' is already registered and will be overwritten.")
        
        self._skills[skill.name] = skill
        logger.info(f"Registered Skill: '{skill.name}' - {skill.description[:60]}...")
        return skill

    def get(self, name: str) -> Optional[Skill]:
        """
        Retrieves a registered Skill by name.
        """
        return self._skills.get(name)

    def list_skills(self) -> List[Skill]:
        """
        Returns all registered skills.
        """
        return list(self._skills.values())

    def get_langchain_tools(self) -> List[BaseTool]:
        """
        Exports all registered skills as a list of compatible LangChain Tools.
        """
        return [skill.to_langchain_tool() for skill in self._skills.values()]


# Create a global singleton instance of the registry for easy decorator registration
registry = SkillRegistry()


def register_skill(skill_instance: Skill) -> Skill:
    """
    Utility decorator or direct registration wrapper.
    """
    return registry.register(skill_instance)
