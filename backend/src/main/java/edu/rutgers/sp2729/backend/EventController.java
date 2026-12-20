package edu.rutgers.sp2729.backend;

import jakarta.validation.Valid;
import java.util.List;
import org.springframework.http.HttpStatus;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.ResponseStatus;
import org.springframework.web.bind.annotation.RestController;

@RestController
@RequestMapping("/api/events")
public class EventController {
    private final EventStore store;
    private final DescriptionService descriptions;

    public EventController(EventStore store, DescriptionService descriptions) {
        this.store = store;
        this.descriptions = descriptions;
    }

    /** Called by the Pi when it confirms a detection. */
    @PostMapping
    @ResponseStatus(HttpStatus.CREATED)
    public DetectionEvent create(@Valid @RequestBody DetectionEvent event) {
        return store.save(event, descriptions.describe(event));
    }

    /** Called by the app to show event history. */
    @GetMapping
    public List<DetectionEvent> list() {
        return store.newestFirst();
    }
}
