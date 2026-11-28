package com.flbehavior.coordinator.event;

import com.flbehavior.coordinator.node.EdgeNode;
import com.flbehavior.coordinator.node.NodeService;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.util.List;
import java.util.UUID;

@Service
public class EventService {

    private final AnomalyEventRepository eventRepository;
    private final NodeService nodeService;

    public EventService(AnomalyEventRepository eventRepository, NodeService nodeService) {
        this.eventRepository = eventRepository;
        this.nodeService = nodeService;
    }

    @Transactional
    public EventResponse recordEvent(String nodeToken, CreateEventRequest request) {
        EdgeNode node = nodeService.verifyAndTouchNode(request.nodeId(), nodeToken);

        AnomalyEvent event = new AnomalyEvent(
                node,
                request.modelVersion(),
                request.anomalyScore(),
                request.thresholdUsed(),
                request.inferenceLatencyMs(),
                request.detectedAt()
        );

        AnomalyEvent saved = eventRepository.save(event);
        return EventResponse.from(saved);
    }

    @Transactional(readOnly = true)
    public List<EventResponse> getRecentEvents() {
        return eventRepository.findTop50ByOrderByDetectedAtDesc().stream()
                .map(EventResponse::from)
                .toList();
    }

    @Transactional(readOnly = true)
    public List<EventResponse> getEventsByNode(UUID nodeId) {
        return eventRepository.findTop50ByNodeIdOrderByDetectedAtDesc(nodeId).stream()
                .map(EventResponse::from)
                .toList();
    }
}
