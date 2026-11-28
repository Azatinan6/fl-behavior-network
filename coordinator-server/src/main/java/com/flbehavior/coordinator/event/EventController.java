package com.flbehavior.coordinator.event;

import jakarta.validation.Valid;
import org.springframework.http.HttpStatus;
import org.springframework.web.bind.annotation.*;

import java.util.List;
import java.util.UUID;

@RestController
@RequestMapping("/api/v1/events")
public class EventController {

    private final EventService eventService;

    public EventController(EventService eventService) {
        this.eventService = eventService;
    }

    @PostMapping
    @ResponseStatus(HttpStatus.CREATED)
    public EventResponse createEvent(
            @RequestHeader("X-Node-Token") String nodeToken,
            @Valid @RequestBody CreateEventRequest request
    ) {
        return eventService.recordEvent(nodeToken, request);
    }

    @GetMapping
    public List<EventResponse> listRecentEvents() {
        return eventService.getRecentEvents();
    }

    @GetMapping("/node/{nodeId}")
    public List<EventResponse> listEventsByNode(@PathVariable UUID nodeId) {
        return eventService.getEventsByNode(nodeId);
    }
}
