# 心理危机干预知识库

本目录存放心理干预知识文档,用于RAG向量检索。

## 支持的文件格式
- PDF (.pdf)
- Markdown (.md)
- 纯文本 (.txt)

## 建议收集的知识来源

1. **心理危机干预指南** - 学校心理健康中心提供的干预SOP
2. **CBT认知行为疗法手册** - 认知行为疗法基础知识和自助技巧
3. **常见心理问题Q&A** - 抑郁、焦虑、失眠等常见问题及应对方法
4. **大学生心理健康手册** - 针对大学生群体的心理健康指南
5. **危机干预热线信息** - 全国心理援助热线等信息

## 使用方法

将文档放入本目录后,启动服务并调用:

```bash
# 构建知识库
curl -X POST http://localhost:8000/api/knowledge/build \
  -H "Content-Type: application/json" \
  -d '{"directory": "./knowledge_base"}'
```

或通过启动脚本:
```bash
python -c "from rag.knowledge_base import KnowledgeBase; kb = KnowledgeBase(); kb.build_vectorstore(directory='./knowledge_base')"
```
